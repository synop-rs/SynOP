# Tensorzustände und Schutz vor `NaN`/`Inf`-Ausbreitung

:::tldr
- **Gelöstes Problem** | Ungültige Zahlen (`NaN`) oder Unendlichkeiten (`Inf`) breiten sich in Gewichte und `AdamW`-Momente (`m`, `v`) aus und zerstören den gesamten Trainingslauf.
- **Ablaufpfad** | ungeprüfte Eingabe (`Unverified`) -> maskensicher (`MaskSafe`) / vollständig endlich (`Finite`) -> 4-Byte-Fehlerflag -> geprüfte Gradienten (`VerifiedGrads`) -> `step_verified`
- **Laufzeitkosten** | `0 B` Zusatzspeicher für die Zustandstrennung; statt nach jeder Operation die GPU anzuhalten, wird nur einmal an der Schrittgrenze geprüft.
:::

---

## 1. Wichtige Grundbegriffe vorab

Zunächst definieren wir die technischen Begriffe und Fehlerursachen in diesem Dokument.

- **`NaN` (Not a Number, ungültiger Zahlenwert)**: Ein Gleitkommaergebnis, das mathematisch nicht bestimmt ist, z. B. `0 / 0`, `√(-1)` oder `Inf - Inf`. Einmal entstanden, ergibt jede weitere Addition oder Multiplikation mit normalen Zahlen weiterhin `NaN`.
- **`Inf` (`+Inf` / `-Inf`, Unendlichkeit)**: Ein Überlauf über den größten darstellbaren `f32`-Wert (ca. `3.4 × 10^38`) ergibt `+Inf`; Divergenz ins Negative wie bei `log(0)` ergibt `-Inf`. In Attention-Schichten wird `-Inf` absichtlich in Masken gesetzt, um zukünftige Token auszublenden.
- **`FFI` (Foreign Function Interface)**: Die Schnittstelle, über die andere Sprachen wie Python, C++, C# oder Java direkt Funktionen der in Rust geschriebenen SynOP-Engine aufrufen. An Sprachgrenzen ist die Typprüfung schwächer, sodass ungeprüfte Arrays oder fehlerhafte Werte leicht einsickern können.
- **Host-Device-Synchronisierung**: Die CPU (Host) pausiert und wartet, bis die GPU (Device) fertig gerechnet hat, um ein Ergebnis auszulesen. Geschieht das nach jeder Operation, bricht die GPU-Pipeline ständig ab und die Trainingsgeschwindigkeit fällt drastisch.
- **Optimizer-Momente (`m`, `v`)**: Puffer, in denen ein Optimizer wie `AdamW` den laufenden Mittelwert (`m`) und den quadratischen Mittelwert (`v`) vergangener Gradienten speichert. Gelangt ein einziges `NaN` hinein, bleiben alle künftigen Gewichts-Updates dauerhaft `NaN`.

---

## 2. Das Problem und der Lösungsansatz von SynOP

Entsteht während Backpropagation oder Attention auch nur ein einziges `NaN` oder `Inf`, fließt es direkt in den Optimizer und kontaminiert `m`, `v` sowie sämtliche Modellgewichte. Umgekehrt zerstört eine Host-Device-Synchronisierung nach jedem einzelnen Operator den Trainingsdurchsatz.

IEEE-754-konforme Rechenwerke auf CPU und GPU können die **Entstehung** von `NaN`/`Inf` bei `0 / 0` oder Überläufen physikalisch nicht verhindern. Deshalb zieht SynOP drei klare Grenzen, um die **Ausbreitung** in die Gewichte zu stoppen:

1. **Zustandstrennung an der Eingabegrenze**: Werte aus externen Quellen, `FFI` oder Checkpoints werden über eigene Typen strikt von geprüften Werten getrennt.
2. **Nur ein 4-Byte-Fehlerflag während des Schritts**: Statt nach jeder Operation anzuhalten, werden nur Fehlerart und Tag der ersten auslösenden Operation akkumuliert.
3. **Single-Pass-Prüfung direkt vor dem Gewichts-Update**: L2-Norm-Berechnung und Endlichkeitsprüfung erfolgen in einem einzigen Durchlauf; bei Fehlern wird der Schritt verworfen, ohne die Gewichte zu berühren.

---

## 3. Die drei Tensorzustände und das Fehlerflag

Selbst identische `f32`-Arrays lassen je nach Einsatzzweck unterschiedliche Werte zu. SynOP unterscheidet sie zur Kompilierzeit über drei Zustände und ein 4-Byte-Flag.

:::cards
@card [Zustand 1] `Unverified` (ungeprüfte Eingabe)
Tensoren frisch aus einer `FFI`-Grenze, einem gespeicherten Checkpoint oder von externen Aufrufern. Erst nach der Umwandlung in `Finite` oder `MaskSafe` über eine Prüfungsfunktion dürfen sie an Operationen für endliche Werte übergeben werden.

@card [Zustand 2] `MaskSafe` (`NaN`·`+Inf` verboten, `-Inf` erlaubt)
Tensoren, die legitimerweise `-Inf` enthalten, wie kausale oder Padding-Masken. `NaN` und `+Inf` werden abgewiesen; `softmax_mask_safe` bereinigt Zeilen, die komplett aus `-Inf` bestehen, zu `0.0` statt `0 / 0 = NaN` und gibt `Finite` zurück.

@card [Zustand 3] `Finite` (`NaN`·`+Inf`·`-Inf` komplett verboten)
Tensoren wie Gewichte, Aktivierungen, Verluste oder RL-Rewards, deren Elemente nachweislich alle endlich sind. Sie können ohne Kopie auch an Operationen übergeben werden, die `MaskSafe` erwarten.

@card [Fehlerflag] `DeviceNumericStatus` (`4 B`)
Ein 4-Byte-Flag, das ohne Host-Device-Synchronisierung die Fehlerart (`NaN`, `+Inf`, `-Inf`) sowie den Tag der ersten fehlerauslösenden Operation (`op_tag`) aufzeichnet. An der Schrittgrenze wird es einmalig gelesen und auf `0` zurückgesetzt.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: FFI · Checkpoint · externe Eingabe
    Unverified --> Finite: verify_finite() (weist NaN, ±Inf ab)
    Unverified --> MaskSafe: verify_mask_safe() (weist NaN, +Inf ab)
    Finite --> MaskSafe: into_mask_safe() (ohne Zusatzkosten)
    Finite --> Finite: add_finite() (Überlaufprüfung)
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() (reine -Inf-Zeilen -> 0.0)
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
@col bad Einheitliche Tensor-API (ein einziger `f32`-Typ)
- Gewichte, `-Inf`-Attention-Masken und ungeprüfte `FFI`-Puffer teilen denselben Typ.
- Fehlt nur an einer Stelle eine Masken- oder `NaN`-Prüfung, zeigt sich der Fehler erst tausende Schritte später als `loss=nan`.
- `optimizer.step(params, grads)` nimmt kontaminierte Gradienten an und zerstört `m` und `v` in `AdamW` dauerhaft.
- Eine Ursachensuche per `detect_anomaly(True)` synchronisiert nach jeder Operation und bremst die GPU-Pipeline aus.

@col good SynOP Zustandstrennung + Fehlerflag + `VerifiedGrads`
- Die versehentliche Übergabe eines `Unverified`-Tensors an eine `Finite`-Operation scheitert bereits zur Kompilierzeit.
- `softmax_mask_safe` wandelt `MaskSafe`-Logits mit vollständigen `-Inf`-Zeilen sauber in endliche `0.0`-Wahrscheinlichkeiten (`Finite`) um.
- Während des Schritts wird ohne Synchronisierung nur das 4-Byte-Flag mit Fehlerart und erstem `op_tag` aktualisiert.
- `Optimizer::step_verified` lässt sich ohne gültiges `VerifiedGrads<'a>` gar nicht aufrufen.
:::

---

## 5. Konkreter Ablauf eines Trainingsschritts

Im Mixed-Precision-Training skaliert `GradScaler` den Verlust um den Faktor `scale` hoch, um Gradienten-Underflow (Abrundung winziger `f16`-Werte auf `0`) zu vermeiden, und teilt vor dem Update wieder durch `scale`. Entsteht dabei durch Überschreiten der `f16`/`f32`-Grenzen ein `Inf`, muss `scale` verringert (Backoff) und der Schritt übersprungen werden.

In SynOP erledigen `VerifiedGrads::verify`, `clip_and_verify` und `GradScaler::try_unscale_and_verify` diese Prüfung und die L2-Norm-Berechnung in einem einzigen Durchlauf. Bei einer Auffälligkeit wird der gesamte Schritt abgebrochen, bevor die Gewichte (`params`) verändert werden.

```mermaid
sequenceDiagram
    autonumber
    participant Op as Kernel / FFI-Grenze
    participant Flag as DeviceNumericStatus (4 B)
    participant Gate as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Op->>Flag: Bei NaN / +Inf / -Inf Fehlerbit · ersten Tag setzen
    Note over Op,Flag: Nur Flag-Update ohne Host-Device-Synchronisierung
    Gate->>Flag: check_and_clear()
    alt Flag gesetzt oder nicht-endlicher Gradient erkannt
        Flag-->>Gate: Err(NonFinite)
        Gate-->>Opt: Ok(None) — scale-Backoff, Gewichte · (m, v) unverändert
    else Alle Gradienten endlich und Flag sauber
        Gate->>Gate: Single-Pass L2-Norm + Endlichkeitsprüfung (+ optionales Clipping)
        Gate-->>Opt: Ok(VerifiedGrads&lt;'a&gt;) (unveränderliche Ausleihe verhindert Manipulation)
        Opt->>Opt: Gewichte mit geprüften Gradienten aktualisieren
    end
```

:::steps
#### 1. Externe und `FFI`-Eingaben in `Unverified` verpacken
Aus Checkpoints oder `FFI` stammende Tensoren werden mit `TypedTensor::<Unverified>::from_raw` umschlossen. In diesem Zustand lassen sich Operationen wie `add_finite` nicht kompilieren.

#### 2. An der Eingabegrenze zu `Finite` oder `MaskSafe` aufwerten
Gewichte und Aktivierungen werden über `verify_finite`, Attention-Masken über `verify_mask_safe` geprüft. Abgewiesene Werte setzen sofort das Fehlerbit in `ctx.numeric_status()`.

#### 3. Maskierte Logits mit `softmax_mask_safe` bereinigen
Tensoren mit additiver Maske verbleiben im Zustand `MaskSafe`. Nach `softmax_mask_safe` werden selbst reine `-Inf`-Zeilen als endliche `0.0`-Wahrscheinlichkeiten im Zustand `Finite` zurückgegeben.

#### 4. Gewichts-Update erst nach Ausstellung von `VerifiedGrads<'a>`
`verify`, `clip_and_verify` oder `GradScaler::try_unscale_and_verify` bestätigen L2-Norm und Endlichkeit und übergeben das Token an `step_verified`. Solange das Token lebt, verhindert Rusts Borrow-Checker jede Veränderung der Gradienten.
:::

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Keine Blockade der IEEE-754-Entstehung im Rechenwerk**: `0 / 0` oder Überläufe können innerhalb eines Kernels weiterhin auftreten; SynOP schützt die **Grenze, an der fehlerhafte Werte in Gewichte und Optimizer-Zustand übergehen würden**.
- **Kompatibilitätspfad `Optimizer::step()`**: Neben `step_verified()` definiert das Trait weiterhin `step()` für ungeprüfte `&[&DenseTensor]`.
- **Anbindung des 4-Byte-Flags in GPU-Kerneln noch im Ausbau**: Das Bitlayout von `DeviceNumericStatus` ist für GPU-`atomicOr` ausgelegt, wird aber noch nicht von allen GPU-Kerneln direkt beschrieben. Auf Nicht-Host-Geräten erkennt `VerifiedGrads` daher `NaN`/`Inf` über `l2_norm_sq_f32` (Quadratsumme; dabei wird `-Inf` durch das Quadrieren zu `+Inf`, und es wird der Tensor- statt des Elementindex gemeldet).
- **Umfang der Eingangsvalidierung**: Die elementweise Prüfung in `verify_finite` / `verify_mask_safe` arbeitet derzeit auf Host-zugänglichen Tensoren (`as_host_f32()`).
- **Terminalwarnungen und Frühdiagnose**: Mit `SYNOP_WARN_NON_FINITE=1` werden Fehler- und Skip-Ereignisse direkt im Terminal ausgegeben. Um übermäßige Logit-Spitzen oder Entropiekollaps vor dem Auftreten von `NaN` zu erkennen, steht `synop-inspect::analyze_logit_entropy` bereit.

---

:::details Implementierungsspezifikation (Rust-Typen · Bitlayout · Verträge)
| Symbol | Layout / Signatur | Garantie |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` (`0 B`) | `const`-Assertion prüft `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()`. |
| `DeviceNumericStatus` | `AtomicU32` (`4 B`) | Lock-freies CAS bewahrt den ersten `op_tag` und verknüpft Fehlerbits per OR. |
| `FLAG_NAN` | Bit 31 (`1u32 << 31`) | Wird bei Beobachtung von `NaN` gesetzt. |
| `FLAG_POS_INF` | Bit 30 (`1u32 << 30`) | Wird bei Beobachtung von `+Inf` gesetzt. |
| `FLAG_NEG_INF` | Bit 29 (`1u32 << 29`) | Wird bei Beobachtung von `-Inf` gesetzt. |
| `OP_TAG_MASK` | Bits 0..=28 (`0x1FFF_FFFF`) | Bewahrt den ersten nicht-null Operations-Tag als Ursache. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | Private Felder verhindern Fälschung; unveränderliche Ausleihe sperrt Änderungen während der Lebensdauer. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | Bei nicht-endlichen Werten/Überlauf: `scale`-Backoff, `skipped_steps` erhöhen, Latch löschen und `Ok(None)` zurückgeben. |
| `SYNOP_WARN_NON_FINITE=1` | Umgebungsvariable | Gibt `[SYNOP CRITICAL]` / `[SYNOP WARN]` nur im Fehler-/Skip-Zweig auf `stderr` aus (0 Overhead im Normalfall). |
:::
