# Block-Quantisierung und deterministische `Philox`-Zufallszahlen

:::tldr
- **Gelöstes Problem** | Hohe Speicher- und Bandbreitenkosten von `f32`-Gewichten und KV-Vektoren, Block-Skalenverschwendung durch Ausreißer (Outlier) sowie fehlende Reproduzierbarkeit, Modulo-Bias und `ln(0)`-Fehler durch gemeinsam genutzte globale RNG-Zustände.
- **Ablaufpfad** | Block-Quantisierung mit festem Layout (`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`) + Online-**TurboQuant** auf Basis orthogonaler `Philox`-Rotation (`RHT` + `Lloyd-Max` + `1-Bit-QJL`) + zustandsloses `Philox4x32-10` mit `(key, counter)` · Isolation über `13` `RngDomain`-Tags
- **Laufzeitkosten** | 4-Wort-Blockcache reduziert `Philox`-Aufrufe um den Faktor 4; Kompression auf `2.06` bis `8.50` Bit pro Gewicht sowie Online-KV-Kompression mit `TurboQuant` auf 3–4 Bit (bis zu `4,7×` ggü. FP16).
:::

---

## 1. Wichtige Grundbegriffe vorab

Zunächst klären wir die zentralen Begriffe zu Quantisierung und Zufallszahlenerzeugung.

- **Block-Quantisierung**: Eine Gruppe von `N` aufeinanderfolgenden Gleitkommazahlen (z. B. `32`, `64` oder `256`) wird als Block zusammengefasst. Statt für jedes Element eigene Exponentenbits zu speichern, teilt sich der gesamte Block **einen gemeinsamen Skalierungsfaktor**. So bleiben relative Größenverhältnisse innerhalb des Blocks erhalten, während Speicherbedarf und Speicherbandbreite stark sinken.
- **Nibble und LUT (Lookup-Tabelle)**: Ein **Nibble** entspricht `4 Bit` (ein halbes Byte); in einem Byte passen somit zwei Werte. Eine **LUT** speichert häufig benötigte Gleitkommawerte vorab in einem Array, sodass pro Gewicht nur der kurze Index abgelegt wird.
- **`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`**:
  - **`FP8`**: `1-Byte` (`8-Bit`) Gleitkommaformat (`E4M3`: 4 Exponenten- / 3 Mantissenbits für höhere Präzision; `E5M2`: Fokus auf Dynamikbereich).
  - **`GGUF` K-quant**: Kompressionsformate mit festen Byte-Blöcken für `32` oder `256` Gewichte inklusive Skalierung (`Q4_0`, `Q8_0`, `Q4_K`–`Q6_K`, `IQ2_XXS`).
  - **`NF4` (NormalFloat 4-bit)**: Das in `QLoRA` eingesetzte Verfahren mit einer auf normalverteilte Gewichte abgestimmten `16`-Einträge-`LUT` und zusätzlicher Kompression der Skalierungsfaktoren (doppelte Quantisierung).
  - **`MXFP4`**: Der `OCP`-Standard für Mikroskalierung, der `32` `4-Bit`-Gleitkommazahlen mit einem gemeinsamen Zweierpotenz-Skalierungsfaktor (`1 B`, `F8E8M0FNU`) paart.
  - **`NVFP4`**: Ein zweistufig skaliertes `4-Bit`-Format für NVIDIA Blackwell (`QuantScheme::Nvfp4E2M1`). Jeweils `16` `FP4 E2M1`-Elemente (`8 B`) besitzen einen `1 B`-Blockskalierer (`F8E4M3FN`), darüber liegt ein globaler `f32`-Tensorskalierer (halbe Blockgröße gegenüber `MXFP4` für bessere Ausreißertoleranz, inklusive Zero-Block-Guard, der bei `s_eff == 0.0` statt `NaN` sauber `0.0` liefert).
- **TurboQuant (`TurboQuant_mse` · `TurboQuant_prod`)**: Ein von Google Research vorgeschlagenes **datenunabhängiges (data-oblivious) Online-Quantisierungsverfahren für Vektoren und KV-Caches**. Ohne vorherige Kalibrierung und mit `0 B` Block-Min/Max-Metadaten erzeugt es (1) deterministische Vorzeichen via `Philox4x32` für eine orthogonale **randomisierte schnelle Walsh-Hadamard-Transformation (RHT/FWHT)** in `O(d log d)`, um konzentrierte Ausreißerenergie gleichmäßig auf alle Koordinaten zu verteilen, und (2) komprimiert mit informationstheoretisch optimalen skalaren **Lloyd-Max-Zentroiden (`2`/`3`/`4` Bit)** für $\mathcal{N}(0, 1)$ (`TurboQuant_mse`). Bei bias-kritischen Operationen wie Attention-Skalarprodukten ($\langle q, k \rangle$) ergänzt (3) eine **erwartungstreue 1-Bit-QJL-Restskizze** (Quantized Johnson-Lindenstrauss) auf dem `(b-1)`-Bit-MSE-Residuum $r = x - \hat{x}_{\text{mse}}$ das Verfahren zu einem mathematisch **erwartungstreuen (unbiased) Skalarprodukt-Schätzer** (`TurboQuant_prod`).
- **`PRNG` (Pseudo-Random Number Generator)**: Ein Algorithmus, der aus einem Startwert (Seed) deterministisch eine scheinbar zufällige Zahlenfolge berechnet.
- **Global zustandsbehafteter RNG vs. zählerbasierter RNG**: Ein **globaler RNG** (wie `torch.manual_seed`) teilt einen einzigen internen Cursor im gesamten Prozess; ein einziger zusätzlicher Aufruf verschiebt alle nachfolgenden Zahlen. Ein **zählerbasierter RNG** (`Philox4x32-10`) ist eine reine Funktion von `(key, counter)` ohne internen Cursor — dieselbe Koordinate liefert unabhängig von Aufrufreihenfolge und Threads stets exakt denselben Wert.
- **Modulo-Bias**: Wird eine Zufallszahl per `r % bound` auf den Bereich `bound` gekürzt, treten kleinere Reste häufiger auf als größere, sobald `bound` kein Teiler von `2^32` bzw. `2^64` ist.
- **Offenes Intervall `(0, 1)` und `ln(0)`**: Ein Wertebereich ohne `0` und `1`. Da Gumbel-Max-Sampling und Box-Muller-Transformation `ln(u)` berechnen, würde `u == 0.0` sofort `-Inf` erzeugen.

---

## 2. Das Problem und der Lösungsansatz von SynOP

Bei Modellen mit Milliarden von Parametern im Format `f32` (`4 Byte` pro Wert) begrenzt weniger die Speicherkapazität als vielmehr die **Speicherbandbreite beim Laden der Gewichte** die Inferenzgeschwindigkeit. Gleichzeitig koppelt ein gemeinsam genutzter globaler RNG Dropout, Daten-Shuffling, Diffusionsrauschen und Token-Sampling so eng aneinander, dass schon ein zusätzlicher Logging-Zufallszug das gesamte Experiment verändert.

SynOP begegnet beiden Problemen in `synop-dtype` mit zwei Prinzipien:

1. **Block-Quantisierung mit festem Layout + Online-Quantisierung per orthogonaler Rotation (TurboQuant)**: Für die Gewichtsspeicherung nutzen `FP8`, `GGUF`, `NF4`, `MXFP4` und `NVFP4` zur Kompilierzeit feste Blockgrößen (die `NaN`-Prüfung für `FP8` erfolgt per 8-Lane-`SWAR`), während Live-KV-Caches und Embedding-Vektoren per `#![no_std]`-**TurboQuant** (`synop-dtype/src/turboquant.rs`) mittels orthogonaler `Philox4x32`-Rotation, Lloyd-Max und erwartungstreuer 1-Bit-QJL-Restskizze mit `0 B` Block-Min/Max-Metadaten komprimiert werden.
2. **Domänengetrennte Zähler-Zufallszahlen**: Statt eines globalen Seeds sorgen ein `16-Byte` `PhiloxKey`, ein `u64`-Zähler und `13` eindeutige `RngDomain`-Tags dafür, dass sich Subsysteme gegenseitig nicht beeinflussen. Auch die orthogonalen Rotationsvorzeichen und QJL-Projektionsmatrizen von TurboQuant nutzen direkt dieses `Philox4x32` und garantieren damit Bit-Identität über Geräte und Sprachen hinweg.

---

## 3. Kernarchitektur

:::cards
@card [FP8-Familie] 9 Wrapper-Typen (`1 B`)
Stellt `F8E4M3FN`, `F8E5M2`, `F8E3M4`, `F8E4M3`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E4M3B11FNUZ`, `F8E8M0FNU` und `F8E5M3FNU` bereit. Enthält `DECODE_LUT[256]` sowie die verzweigungsfreie 8-Lane-Prüfung `swar_has_nan_u64`.

@card [GGUF] K-quant und Basisblöcke
Feste Byte-Blöcke: `Q4_0` (`18 B/32`), `Q8_0` (`34 B/32`), `IQ4_NL` (`18 B/32`), `Q4_K` (`144 B/256`), `Q5_K` (`176 B/256`), `Q6_K` (`210 B/256`), `IQ2_XXS` (`66 B/256`).

@card [NF4 · MXFP4 · NVFP4] Spezialisierte 4-Bit-Codecs
`Nf4DoubleQuantCodec` (`8 B`) arbeitet mit `block_size: 64`, `dq_group_size: 256` und `16`-Einträge-`NF4_LUT`. `Mxfp4Codec` (`0 B`) packt `32` `FP4_E2M1FN` (`16 B`) + `F8E8M0FNU` (`1 B`); `Nvfp4TwoLevelCodec` (`0 B`) packt `16` `FP4 E2M1` (`8 B`) + `F8E4M3FN` (`1 B`) + globalen `f32`-Skalierer.

@card [TurboQuant] Orthogonale Rotation + Lloyd-Max + 1-Bit-QJL
`synop-dtype/src/turboquant.rs` (`#![no_std]`, `#![forbid(unsafe_code)]`, ohne `libm`). Stellt 2-Runden-RHT/FWHT-Rotation via `Philox4x32` (`rht_forward_inplace`), optimale `2`/`3`/`4`-Bit-Lloyd-Max-Codebücher (`TurboQuant_mse`) sowie die erwartungstreue 1-Bit-QJL-Restskizze für Skalarprodukte (`TurboQuant_prod`) mit 6-Sprachen-Parität (`Rust` · `Python` · `TypeScript` · `C99/C++20` · `C#` · `Java 23`) bereit.

@card [Deterministische Zufallszahlen] `PhiloxRng` · `13` `RngDomain`-Tags
Berechnet und cached 4-Wort-Zufallsblöcke aus `(key, counter)` per `Philox4x32-10`. Lemire-Rejection-Sampling eliminiert Modulo-Bias, und das `53-Bit` `f64`-Intervall `(0, 1)` schließt `ln(0)` aus.
:::

```mermaid
flowchart TD
    subgraph SEED["Basis-Seed und Domänentrennung"]
        ROOT["Benutzer-Seed (u64)"]:::copper
        DOM["13 RngDomain 64-Bit-Tags<br/>Init · Dropout · Shuffle · Sampling · Diagnose"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>10-Runden fold_in für Domäne · Stream"]:::teal
    end

    subgraph ENGINE["Philox4x32-10 Zähler-Engine"]
        BLK["PhiloxRng (4-Wort-Blockcache)<br/>4× weniger Aufrufe"]:::teal
        OUT1["53-Bit f64 offen (0, 1)<br/>kein ln(0) (Box-Muller / Gumbel-Max)"]
        OUT2["Lemire-Rejection-Sampling<br/>u32/u64 ohne Modulo-Bias · Fisher-Yates-Shuffle"]
        OUT3["Rademacher {-1.0, +1.0}<br/>stochastisches Runden · TurboQuant RHT/QJL"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
@col bad Global zustandsbehafteter RNG (`torch.manual_seed`)
- Dropout, Daten-Shuffling, Diffusionsrauschen und Token-Sampling teilen einen veränderlichen Cursor.
- Schon ein einziger zusätzlicher Telemetrie-Aufruf oder eine andere Worker-Anzahl ändert alle folgenden Tensoren.
- `r % bound` erzeugt bei Vokabular- oder Datensatzgrößen außerhalb von Zweierpotenzen Modulo-Bias.
- `24-Bit`-`f32`-Zufallszahlen glätten kleine Wahrscheinlichkeiten und behalten das `ln(0)`-Risiko bei Gumbel-Max.

@col good SynOP `PhiloxRng` + `13` `RngDomain`-Tags
- Die Kombination aus `16 B` `PhiloxKey` und `u64`-Zähler liefert unabhängig von Gerät und Thread-Reihenfolge identische Ergebnisse.
- `13` eindeutige 64-Bit-`RngDomain`-Tags trennen Subsysteme über 10 Runden `fold_in` sauber voneinander.
- Lemire-Multiplikations-Rejection (`sample_bounded_u32` / `u64`) beseitigt den Modulo-Bias vollständig.
- Das strikt offene `53-Bit`-`f64`-Intervall (`sample_open01_f64`) verhindert zugleich Präzisionsverlust und `ln(0)`.
:::

---

## 5. Ableitung und Ziehung von Zufallszahlen

:::steps
#### 1. Domänengetrennten `PhiloxKey` erzeugen
Mit `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` oder `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)` wird ein isolierter Schlüssel abgeleitet. Selbst identische `(seed, counter)`-Paare anderer Subsysteme überschneiden sich nicht.

#### 2. Unabhängige Kind-Streams mit `fork(sub_tag)` abspalten
`PhiloxRng::fork` erzeugt per 10-Runden-`fold_in(sub_tag)` unkorrelierte Kind-Generatoren. So reproduzieren Layer- und Rank-Worker bitidentische Sequenzen unabhängig von der Ausführungsreihenfolge.

#### 3. Aufrufkosten mit dem 4-Wort-Blockcache senken
`PhiloxRng` puffert den `[u32; 4]`-Ausgabeblock intern und führt die Verschlüsselungsrunden nur einmal je vier `u32`-Abrufen aus.

#### 4. Sichere Verteilungsfunktion passend zum Zweck wählen
Nutzen Sie `next_open01_f64()` für `ln(u)`-Transformationen, `next_bounded_u64(bound)` für unverzerrte Indexwahl und `shuffle(slice)` für In-Place-Permutationen.
:::

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Block-Quantisierung ist verlustbehaftet**: Die Reduktion von `f32` auf `2` bis `8` Bit erzeugt unvermeidliche Rundungsfehler. Für empfindliche Schichten sollte vorab die Toleranz per `synop-inspect::QuantSensitivityForensics` (SQNR-Messung) geprüft werden.
- **Kompatibilität der FP8-Varianten**: `FNUZ`-Varianten (u. a. AMD CDNA/MI300) und `FN`-Varianten (u. a. NVIDIA Ada/Hopper) unterscheiden sich in `NaN`-Codierung und Exponenten-Bias; es muss der passende Hardware-Wrapper gewählt werden.
- **Hardware-Abdeckung für `NVFP4`**: `Nvfp4TwoLevelCodec` und der allgemeine CPU-Pfad von `quant_matmul` sind per Unit-Tests verifiziert; der native TensorCore-Beschleunigungspfad in `cuda_nvfp4_tensorcore_gemm_raw` erfordert Blackwell-Hardware (SM100/SM120).
- **Zweierpotenz-Bedingung und QJL-Varianz bei TurboQuant**: Die schnelle Walsh-Hadamard-Transformation (`FWHT`) arbeitet nur dann exakt, wenn die Vektordimension `d` eine Zweierpotenz ist (`32`, `64`, `128`, `256` usw.); alle anderen Dimensionen geben `TurboQuantError::DimNotPowerOfTwo` zurück. Zudem ist die 1-Bit-QJL-Korrektur von `TurboQuant_prod` im Erwartungswert unverzerrt (`bias ≈ 0`), weist jedoch pro einzelnem Seed-Sample eine Varianz von $O(\|q\|_2 \|r\|_2 / \sqrt{d})$ auf — für präzisionskritische Köpfe empfiehlt sich daher `4` Bit (`3b MSE + 1b QJL`).

---

:::details Implementierungsspezifikation (Block-Layouts · `Philox`-Konstanten · 13 `RngDomain`-Tags)
`Philox4x32-10`-Konstanten: `M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`, `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`. `SWAR` (`SIMD Within A Register`): Prüft acht `FP8`-Werte innerhalb eines einzigen `64-Bit`-Integers verzweigungsfrei auf `NaN` (`swar_has_nan_u64`).

| Format / Struct | Elemente pro Block | Gepackte Bytes | Bit pro Gewicht (ca.) | Kernmerkmale |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | `1` | `1 B` | `8.00` | `9` Wrapper; `DECODE_LUT[256]`; 8-Lane-SWAR-`NaN`-Check |
| `GgufQ8_0Block` | `32` | `34 B` | `8.50` | `32 × i8` + `2 B` Skalierung |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | `32` | `18 B` | `4.50` | `16 B` gepackte Nibbles + `2 B` Skalierung |
| `GgufQ4KBlock` | `256` | `144 B` | `4.50` | K-quant-Superblock mit Subblock-Skalierungen |
| `GgufQ5KBlock` | `256` | `176 B` | `5.50` | 5-Bit-K-quant-Superblock |
| `GgufQ6KBlock` | `256` | `210 B` | `6.56` | 6-Bit-K-quant-Superblock |
| `GgufIq2XxsBlock` | `256` | `66 B` | `2.06` | Ultra-Low-Bit-Importance-Quantisierungsblock |
| `Mxfp4Codec` (`0 B` ZST) | `32` | `16 B` + `1 B` Skalierung | `4.25` | `FP4_E2M1FN` + gemeinsamer `F8E8M0FNU` (`2^-127..=2^127`, `0xFF`=`NaN`) |
| `Nvfp4TwoLevelCodec` (`0 B` ZST) | `16` | `8 B` + `1 B` + globales `f32` | `~4.50` (+`4 B` global) | `FP4 E2M1` + `F8E4M3FN`-Blockskalierer + globaler `f32`-Skalierer; Zero-Block-Guard; GPU-GEMM-Einstieg (`cuda_nvfp4_tensorcore_gemm_raw`) |
| `Nf4DoubleQuantCodec` (`8 B`) | `64` (`dq=256`) | `32 B` Nibbles + dq-Skalierung | `~4.13` | `[-1.0, +1.0]` `16`-Einträge-`NF4_LUT`, MSB-first-Nibbles |
| `TurboQuantCodec` (`MSE` 2/3/4b) | `d` (`2^k`, z. B. `128`) | `d·b/8` + `4 B` Norm | `2.25` / `3.25` / `4.25` | 2-Runden-RHT/FWHT via `Philox4x32` + $\mathcal{N}(0,1)$-Lloyd-Max-Zentroide, 0 B Block-Min/Max-Metadaten |
| `TurboQuantCodec` (`Prod` 3/4b) | `d` (`2^k`, z. B. `128`) | `d·(b-1)/8` + `d/8` QJL + `8 B` | `3.50` / `4.50` | `(b-1)`-Bit-MSE + erwartungstreue 1-Bit-QJL-Restskizze; unverzerrte Skalarprodukt-Schätzung $\widehat{\langle q, k\rangle}$; 6-Sprachen-Parität via FFI/Bindings |

| `RngDomain`-Konstante | Hex-Tag | Isoliertes Subsystem |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | Parameter-Initialisierung |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Dropout-Masken |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | Initiales latentes Diffusionsrauschen |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | Rauschinjektion bei Denoising-Schritten |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | Zeitschritt-Sampling im Training |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | Diffusion-LM Token-Maskierung / Korruption |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | Diffusion-LM Rückwärtssampling |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | Diffusion-LM Konfidenz-Remasking |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | Autoregressives Token-Sampling |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | Verifikation bei spekulativem Dekodieren |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | Dataset- / Batch-Fisher-Yates-Shuffle |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | Randomisiertes lineares Algebra-Sketching |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | Sampling- / Diagnose-Telemetrie |
:::
