# Hub-and-Spoke-IR vs. chirurgischer AST-Rewriter

:::tldr
- **Gelöstes Problem** | Eine direkte 1:1-Konvertierung zwischen $N = 7$ Dialekten (PyTorch, HuggingFace, JAX Flax Linen/NNX/Pure, SynOP) erfordert $N(N-1) = 42$ Brücken. Wird zudem dynamischer Code mit KV-Cache-Verzweigungen, MoE-Routing oder `for`/`while`-Schleifen zwangsweise in einen flachen statischen Graphen übersetzt, geht der ursprüngliche Kontrollfluss verloren.
- **Integriertes Design** | `synop-translate` leitet jede Konvertierung durch einen zentralen Hub (`2N = 14` Spokes). `transpile_code(mode="auto")` verzweigt statische DAGs automatisch auf die **kanonische IR (`SynopCanonicalModel` + `DialectVerifier` + `WeightTranslator` + `HubOracle`)** und dynamischen Kontrollfluss auf den **chirurgischen `SourceRewriter` (`RewriteRegistry`, 58 `CanonicalOpKey`-Einträge)**.
- **Laufzeit- & Sprachunterstützung** | Durchgehend `#![forbid(unsafe_code)]` in `synop-translate`, Unterstützung für 20 HuggingFace-Modellfamilien (`HfIngest`), Orakel-Zertifizierung mit `f64`-Akkumulation in reinem Rust sowie gleichwertige Unterstützung in **6 Entwicklersprachen: Rust, Python, TypeScript, C99/C++20, C#/Unity und Java 23**.
:::

---

## 1. Zentrale Begriffe vorab

- **Hub-and-Spoke-Konvertierung**: Statt Framework $A \to B$ direkt zu verbinden, wird jeder Quelldialekt in eine **einzige neutrale Zwischenrepräsentation (Hub: `SynopCanonicalModel`)** gehoben und von dort in den Zieldialekt ausgegeben. Ein neuer Dialekt erfordert somit nicht $2N$ neue Brücken, sondern nur **2 (1 Inbound + 1 Outbound)**.
- **Dialekt (`FrameworkDialect`)**: Framework-spezifische Syntax und Konvention für dasselbe Deep-Learning-Modell. SynOP behandelt die 7 Dialekte `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx` und `JaxPure` gleichberechtigt.
- **In-Place-Bereinigung (In-Place Purification)**: Operationen wie PyTorchs `x.add_(y)` oder `relu_(x)`, die bestehenden Tensorspeicher überschreiben, kollidieren in funktionalen (JAX) oder SSA-Graphen mit dem Rückwärtsdurchlauf. `DialectVerifier` wandelt sie automatisch in reine SSA-Operationen (`purified`) um, die einen neuen Wert zurückgeben.
- **RNG-Lifting (Stateful RNG Lifting)**: Hebt PyTorchs impliziten globalen Zufallszustand (`torch.randn`) in die explizite Schlüsselübergabe (`PhiloxRng` / `PRNGKey`) von JAX/SynOP an, um deterministische Reproduzierbarkeit zu wahren.
- **Chirurgischer AST-Rewriter**: Anstatt den gesamten Code in einen statischen Graphen zu glätten und neu zu generieren, bleiben `if`/`for`/`while`, Hilfsmethoden und Rückgabe-Tupel des ursprünglichen abstrakten Syntaxbaums (AST) erhalten, während **nur Framework-Symbole und Argumentkonventionen lokal ersetzt werden**.

---

## 2. Auftretende Probleme und Lösungsansatz von SynOP

Bei der Portierung realer Modelle zwischen Frameworks treten vor allem 3 Fehlerbilder auf:

1. **Explosion der Wartungskosten durch $O(N^2)$ Brücken**: Paarweise Verbindungen zwischen 7 Dialekten ergeben 42 Konverter, in denen Gewichts-Transpositionen (`OIHW ↔ HWIO`), `fused QKV`-Aufteilungen und `RoPE`-Interleave/Half-Regeln jeweils dupliziert werden müssen.
2. **Verlust dynamischen Kontrollflusses**: Reale Modellquellen mit KV-Cache-Verzweigungen, MoE-Routing, `ModuleList`-Schleifen oder `tuple`/`dict`-Mehrfachrückgaben verlieren ihre Verzweigungslogik, wenn sie in einen rein statischen DAG gezwungen werden.
3. **Ungeprüfte numerische Abweichungen**: Selbst syntaktisch korrekter Code liefert stillschweigend falsche Ergebnisse, sobald eine einzige Gewichtstransposition, In-Place- oder RNG-Regel verrutscht.

SynOP begegnet dem mit einem **dualen Pfad plus zentraler Orakel-Zertifizierung** in `synop-translate`:
- **Statische Modelle / HuggingFace-Konfigurationen**: Durchlaufen genau einmal die zentrale Pipeline `SynopCanonicalModel` → `DialectVerifier` (In-Place-Bereinigung, RNG-Lifting) → `WeightTranslator` (`WeightRemapPlan`: `OIHW↔HWIO`, `fused QKV`-Split/Merge, `RoPE`-Layout) → `HubOracle` (Golden-Check mit `f64`-Akkumulation und `PhiloxRng`).
- **Modelle mit dynamischem Kontrollfluss**: Erkennt `has_dynamic_control_flow()` Verzweigungen, Schleifen, Comprehensions, `ModuleList` oder Mehrfachrückgaben, übergibt das System den Code an den `SourceRewriter`, der die Originalstruktur bewahrt und nur Symbole über die Rust-`RewriteRegistry` (58 `CanonicalOpKey` als SSOT) umschreibt.

---

## 3. Kernarchitektur

:::cards
- **7 `FrameworkDialect`-Varianten (`ir.rs`)** | Integriert `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx` und `JaxPure` samt `HfIngest` (Import von `config.json` für 20 HF-Modellfamilien)
- **Statische Hub-Pipeline (`verifier.rs`, `weights.rs`, `oracle.rs`)** | `DialectVerifier::purify_and_verify`, `WeightTranslator::build_remap_plan` (Transposition, QKV-Split, RoPE-Konvertierung), `HubOracle::certify_model_hub` (reines Rust mit `f64`-Akkumulation + `NormChecker`/`GradientChecker`)
- **Chirurgischer `SourceRewriter` (`rewriter.rs`)** | Erhält `if`/`elif`/`else`/`for`/`while`/`ModuleList` und Mehrfachrückgaben vollständig und tauscht nur Framework-Symbole sowie Keyword-Argumente (`KwargProjection`) über die 58-teilige `CanonicalOpKey`-SSOT aus
- **`SynopTranslationHub::weave_all`** | Erzeugt aus einem einzelnen kanonischen Modell oder einer HF-Konfiguration gleichzeitig mehrere Zieldialekte, ein Gewichts-Remapping-Skript (`to_python_script`) und die Prüfquittung (`HubTranslationReceipt`)
:::

```mermaid
flowchart TD
    IN_PT["PyTorch / HuggingFace (20 config-Familien)"]:::copper
    IN_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
    IN_SY["SynOP Python / SynOP Rust"]:::copper
    MODE["mode=auto: has_dynamic_control_flow()"]:::teal
    IR["Statischer Hub: SynopCanonicalModel"]:::teal
    VER["DialectVerifier: In-Place-Bereinigung + RNG-Lifting"]:::teal
    WT["WeightTranslator: OIHW/QKV/RoPE-Remapping"]:::teal
    ORA["HubOracle: f64-Golden-Orakel-Zertifizierung"]:::teal
    RW["SourceRewriter + RewriteRegistry (58er-SSOT)"]:::copper
    OUT["7 Zieldialekte + WeightRemapPlan"]:::slate

    IN_PT --> MODE
    IN_JX --> MODE
    IN_SY --> MODE
    MODE --> IR
    MODE --> RW
    IR --> VER
    VER --> WT
    WT --> ORA
    ORA --> OUT
    RW --> OUT
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
- **Direkte 1:1-Brücken `N(N-1)` / zwangsweises Glätten** | `7` Dialekte erfordern `42` Konverter, und jeder neue Dialekt erzwingt `14` weitere Brücken. Durch das Glätten dynamischer Verzweigungen und Schleifen in einen statischen Graphen verschwinden Hilfsmethoden und Kontrollfluss.
- **SynOP-Hub `2N` Spokes + `mode="auto"`** | Pflegt nur `14` Spokes (`7` Inbound + `7` Outbound). Statische DAGs durchlaufen kanonische IR und numerische `HubOracle`-Zertifizierung, während dynamischer Kontrollfluss über `SourceRewriter` seine Original-AST-Struktur behält.
:::

---

## 5. Ausführungsablauf und Zuordnung auf 6 Entwicklersprachen

:::steps
1. **Modus bestimmen**: `transpile_code(source, target, mode="auto")` parst den Quelltext via `ast.parse(source)` und prüft mit `has_dynamic_control_flow()` auf `If`, `For`, `While`, `IfExp`, `Try`, `ModuleList`, Comprehensions oder Mehrfachrückgaben.
2. **Statischer Pfad (`canonical`)**: Ohne dynamischen Kontrollfluss wird der Code in `SynopCanonicalModel` überführt, durchläuft `DialectVerifier::purify_and_verify()` → `WeightTranslator::build_remap_plan()` → optional `HubOracle::certify_model_hub()` und wird anschließend vom `CodeEmitter` im Zieldialekt ausgegeben.
3. **Dynamischer Pfad (`rewrite`)**: Bei erkanntem Kontrollfluss fragt `SourceRewriter` Regeln und Argument-Mappings für die 58 `CanonicalOpKey`-Einträge aus der Rust-`RewriteRegistry` ab, ersetzt ausschließlich Aufrufe und In-Place-Methoden im Original-AST und erzeugt ein vereinigtes `diff` samt `rewrite_log`.
4. **Quittung zurückgeben**: Beide Pfade liefern ein `MigrationReceipt` mit Zielcode, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, Warnungen und Prüfmetriken.
5. **Gleichwertiger Aufruf aus 6 Entwicklersprachen**: `SynopTranslationHub`, `HfIngest`, `RewriteRegistry`, `WeightTranslator` und `HubOracle` sind über die C99-ABI (`synop_c_translate.h`) in **Rust, Python (`synop.translate`), TypeScript (`synop-node`), C99/C++20 (`synop/translate.hpp`), C#/Unity (`SynOP.Translate`) und Java 23 (`rs.synop.translate`)** verfügbar.
:::

```mermaid
sequenceDiagram
    autonumber
    participant User as Aufrufer
    participant Facade as transpile_code(mode=auto)
    participant AST as has_dynamic_control_flow
    participant Hub as Rust-Hub (synop-translate)
    participant RW as SourceRewriter

    User->>Facade: transpile_code(source, target, mode=auto)
    Facade->>AST: ast.parse(source)
    alt Statischer DAG
        AST-->>Facade: False (canonical)
        Facade->>Hub: ingest -> purify_and_verify -> build_remap_plan
        opt certify_hub
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: Zielcode + IR-JSON + WeightRemapPlan
    else Dynamischer Kontrollfluss erkannt
        AST-->>Facade: True (rewrite)
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: RewriteRegistry abfragen (58 CanonicalOpKey)
        Hub-->>RW: TargetRewriteRule + Bereinigungsregeln
        RW-->>Facade: Umgeschriebener Code + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Eingabesprache des AST-Rewriters**: `has_dynamic_control_flow()` und `SourceRewriter` arbeiten aktuell auf **Python-AST**-Quelltext. Reiner Rust-Modellcode läuft über den kanonischen IR-Pfad (`emitter.rs`) von `SynopCanonicalModel`.
- **Unregistrierte benutzerdefinierte Operatoren**: Benutzerdefinierte C++/CUDA-Erweiterungen außerhalb der 58 `CanonicalOpKey`-Einträge der `RewriteRegistry` werden nicht automatisch ersetzt; sie bleiben unverändert und werden in den Warnungen von `MigrationReceipt` protokolliert.
- **Geltungsbereich von `HubOracle`**: Im kanonischen IR-Pfad zertifizieren `EquivalenceVerifier`/`HubOracle` die numerische Äquivalenz direkt mit `f64`-Akkumulation in reinem Rust. Im dynamischen AST-Rewrite-Pfad sollten nach der Umwandlung beide Frameworks tatsächlich ausgeführt und ihre Ausgaben verglichen werden.

---

:::details Implementierungsspezifikation (58 `CanonicalOpKey`-Einträge und Kernsymbole in `synop-translate`)

| Kategorie | Anzahl | Zentrale `CanonicalOpKey`-Einträge (`rewriter.rs`) |
| :--- | :---: | :--- |
| Layer / Container | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| Aktivierungsfunktionen | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| Arithmetik & elementweise Ops | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| Reduktionsoperationen | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| Form- & Tensorerzeugung | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| Attention / Kontraktion | 2 | `OpSdpa`, `OpEinsum` |
| Zustandsbehaftetes RNG (Lifting) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| In-Place-Mutationen (Bereinigung) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **Gesamt** | **58** | `synop::<category>::<name>` SSOT |

| Kernsymbol | Modul | Aufgabe und Garantie |
| :--- | :--- | :--- |
| `FrameworkDialect` / `SynopCanonicalModel` | `ir.rs` | 7 Dialekte und dialektneutrale kanonische IR |
| `HfIngest` | `hf_ingest.rs` | Import von `config.json` für 20 HuggingFace-Modellfamilien |
| `DialectVerifier` | `verifier.rs` | In-Place-SSA-Bereinigung, RNG-Schlüssel-Lifting, Prüfung der IR-Invarianten |
| `WeightTranslator` | `weights.rs` | Remapping von `OIHW↔HWIO`, `fused QKV`-Split/Merge und `RoPE`-Layout |
| `HubOracle` / `EquivalenceVerifier` | `oracle.rs` | Orakel mit `f64`-Akkumulation in reinem Rust sowie `(rtol, atol)`-/Cosinus-Ähnlichkeitsprüfung |
| `RewriteRegistry` | `rewriter.rs` | SSOT für 58 `CanonicalOpKey` → `TargetRewriteRule` je Dialekt |
| `SynopTranslationHub::weave_all` | `lib.rs` | Gleichzeitige Generierung mehrerer Dialekte aus einer Quelle |
:::
