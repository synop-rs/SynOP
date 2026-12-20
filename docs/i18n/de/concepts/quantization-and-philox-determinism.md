# Was sind Blockquantisierung und Philox-Determinismus?

:::tldr
- **Ziel** | SynOPs Blockquantisierungsformate (FP8, GGUF-K-Quants, NF4, MXFP4) und zählerbasierten `PhiloxRng`-Determinismus verstehen.
- **Kernidee** | Geteilte Skalen pro Block schrumpfen Gewichte auf 2–8 Bits; reine `(key, counter)`-Mathematik ersetzt globalen RNG-Zustand.
- **Garantie** | Verzweigungsfreie 8-Spur-SWAR-NaN-Prüfungen für FP8, unverzerrtes Lemire-Bounded-Sampling und 13 isolierte `RngDomain`-Streams.
:::

---

## 1. Was ist Blockquantisierung?

**Blockquantisierung** fasst `N` aufeinanderfolgende Gleitkommazahlen (z. B. 32, 64 oder 256) zusammen und speichert eine gemeinsame Skala pro Block statt eines vollen FP32-Exponenten pro Gewicht. Das senkt die Speicherbandbreite und erhält den lokalen Dynamikbereich.

`synop-dtype` implementiert vier große Familien in `#![no_std]`-Rust mit exakten Blockgrößen zur Kompilierzeit. Jeder FP8-Wrapper ist auf `1 Byte` geprüft, und jeder Codec bietet deterministische Encode-/Decode-Pfade.

:::cards
@card [1 BYTE] FP8-Familie (9 Wrapper)
`F8E4M3FN`, `F8E5M2`, `F8E3M4`, `F8E4M3`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E4M3B11FNUZ`, `F8E8M0FNU` und `F8E5M3FNU`. Enthält verzweigungsfreie 8-Spur-`swar_has_nan_u64`-Prüfungen.

@card [GGUF] K-Quants & Legacy-Blöcke
Feste Byte-Layouts: `Q4_0` (18B/32), `Q8_0` (34B/32), `IQ4_NL` (18B/32), `Q4_K` (144B/256), `Q5_K` (176B/256), `Q6_K` (210B/256) und `IQ2_XXS` (66B/256).

@card [QLORA] NF4-Doppelquantisierung
`Nf4DoubleQuantCodec` (8B) nutzt `block_size: 64`, `dq_group_size: 256` und `msb_first_nibbles: true`. Bildet 4-Bit-Indizes über die 16-Einträge-`NF4_LUT` in `[-1.0, +1.0]` ab.

@card [OCP] MXFP4 Microscaling (`0 B` ZST)
`Mxfp4Codec` packt 32 `FP4_E2M1FN`-Elemente in 16 Datenbytes plus eine geteilte Zweierpotenz-Skala `F8E8M0FNU` (`2^-127..=2^127`, `0xFF` = `NaN`).
:::

---

## 2. Was ist `Philox4x32-10` und warum globaler RNG scheitert

Ein **zählerbasierter PRNG** berechnet Zufallsbits als zustandslose mathematische Funktion von `(key, counter)`. `Philox4x32` durchläuft 10 Runden Multiply-High-Durchmischung mit festen Konstanten (`M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`, `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`).

Im Gegensatz dazu verändert ein globales `torch.manual_seed` einen einzigen gemeinsamen Cursor über alle Kernel und Layer hinweg. Thread-Scheduling, Batch-Aufteilungen oder ein zusätzlicher Logging-Zug verschieben stillschweigend jede nachfolgende Zufallszahl.

:::compare
@col bad Globaler zustandsbehafteter Seed (`torch.manual_seed`)
- Ein veränderlicher Generator wird von Dropout, Daten-Shuffling, Diffusion und Token-Sampling geteilt.
- Ein einziger Telemetrie-Aufruf oder eine andere Worker-Anzahl verändert alle späteren Tensoren.
- `% bound` erzeugt Modulo-Bias bei Vokabular- oder Datensatzgrößen abseits von Zweierpotenzen.
- 24-Bit-`f32`-Gleichverteilungen quantisieren kleine Wahrscheinlichkeiten und riskieren `ln(0)` in Gumbel-Max.

@col good SynOP `PhiloxRng` + 13 `RngDomain`-Tags
- Reiner 16-Byte-`#[repr(C)] PhiloxKey` + `u64`-Zähler liefert bitidentische Ergebnisse unabhängig von Gerät oder Thread-Reihenfolge.
- `PhiloxKey::from_seed_domain` faltet eines von 13 eindeutigen 64-Bit-`RngDomain`-Tags über 10-Runden-`fold_in` ein.
- Lemire-Multiply-High-Ablehnung (`sample_bounded_u32` / `u64`) beseitigt Modulo-Bias vollständig.
- Strikt offenes 53-Bit-`f64`-Intervall (`sample_open01_f64`) eliminiert 24-Bit-Bias und verhindert `ln(0)`.
:::

```mermaid
flowchart TD
    subgraph SEED["Wurzel-Seed &amp; Domänentrennung"]
        ROOT["Nutzer-Seed (u64)"]:::copper
        DOM["13 RngDomain 64-Bit-Tags<br/>WEIGHT_INIT .. TELEMETRY"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>10-Runden fold_in(domain).fold_in(stream_id)"]:::teal
    end

    subgraph ENGINE["Philox4x32-10 Zähler-Engine"]
        BLK["PhiloxRng (4-Wort-Block-Cache)<br/>4x weniger Chiffre-Aufrufe als zustandsloser Index"]:::teal
        OUT1["53-Bit f64 offen (0, 1)<br/>Box-Muller / Gumbel-Max"]
        OUT2["Lemire-Ablehnungsschranken<br/>Unverzerrtes u32/u64 + Fisher-Yates-Shuffle"]
        OUT3["Rademacher {-1.0, +1.0}<br/>Stochastisches Runden (PhiloxKey)"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 3. Caching, Forking & unverzerrtes Sampling

:::steps
#### 1. Domänengetrennten `PhiloxKey` ableiten
Rufen Sie `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` oder `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)` auf. Identische `(seed, counter)`-Paare in verschiedenen Subsystemen teilen niemals einen Keystream.

#### 2. Unabhängige Kind-Streams mit `fork(sub_tag)` abzweigen
`PhiloxRng::fork` wendet ein vollständiges 10-Runden-`fold_in(sub_tag)` an, um einen unkorrelierten Kind-Generator abzuleiten. Worker pro Layer oder pro Rank reproduzieren bitidentische Streams unabhängig von der Startreihenfolge.

#### 3. Chiffre-Auswertungen mit dem 4-Wort-Block-Cache amortisieren
`PhiloxRng` puffert jeden `[u32; 4]`-Ausgabeblock (`block_idx`, `buf`, `lane`) und füllt nur alle vier `u32`-Züge nach. Das reduziert die `Philox4x32`-Auswertungen gegenüber zustandsloser Indizierung pro Element um den Faktor 4.

#### 4. Exakte Gleichverteilungen, Schranken oder Permutationen ziehen
Nutzen Sie `next_open01_f64()` für `ln(u)`-Transformationen, `next_bounded_u64(bound)` für biasfreie Indizierung und `shuffle(slice)` für unverzerrte In-Place-Fisher-Yates-Permutationen.
:::

---

## 4. Referenztabellen: Quantisierung & alle 13 `RngDomain`-Tags

:::details Block-Layouts der Quantisierung & effektive Präzision
| Format / Struct | Elemente / Block | Gepackte Bytes | Bits / Gewicht (ca.) | Zentrales Detail |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | 1 | `1 B` | 8.00 | 9 Wrapper; `DECODE_LUT[256]`; 8-Spur-SWAR-NaN-Check |
| `GgufQ8_0Block` | 32 | `34 B` | 8.50 | 32×`i8` + 2B-Skala |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | 32 | `18 B` | 4.50 | 16B gepackte Nibbles + 2B-Skala |
| `GgufQ4KBlock` | 256 | `144 B` | 4.50 | K-Quant-Superblock mit gepackten Subblock-Skalen |
| `GgufQ5KBlock` | 256 | `176 B` | 5.50 | 5-Bit-K-Quant-Superblock |
| `GgufQ6KBlock` | 256 | `210 B` | 6.56 | 6-Bit-K-Quant-Superblock |
| `GgufIq2XxsBlock` | 256 | `66 B` | 2.06 | Ultraniedrig-Bit-Block mit Importance-Quantisierung |
| `Mxfp4Codec` (`0 B` ZST) | 32 | `16 B` + `1 B`-Skala | 4.25 | `FP4_E2M1FN`-Daten + geteilte `F8E8M0FNU`-Zweierpotenzskala |
| `Nf4DoubleQuantCodec` (`8 B`) | 64 (`dq=256`) | `32 B` Nibbles + dq-Skala | ~4.13 | 16-Einträge-`NF4_LUT` in `[-1.0, +1.0]`, MSB-first Nibbles |
:::

:::details Alle 13 kanonischen `RngDomain`-64-Bit-Trenn-Tags
| Konstante | Hex-Tag | Isoliertes Subsystem |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | Parameter-Initialisierung |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Dropout-Masken |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | Initiales latentes Diffusionsrauschen |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | Rauschinjektion im Denoising-Schritt |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | Sampling der Trainings-Zeitschritte |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | Token-Maskierung / Korruption für Diffusion-LM |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | Reverse-Sampling für Diffusion-LM |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | Konfidenz-Remasking für Diffusion-LM |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | Autoregressives Token-Sampling |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | Verifikation beim spekulativen Decoding |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | Fisher-Yates-Shuffling für Datensätze / Batches |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | Randomisiertes lineares Algebra-Sketching |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | Sampling- / Diagnosetelemetrie |
:::
