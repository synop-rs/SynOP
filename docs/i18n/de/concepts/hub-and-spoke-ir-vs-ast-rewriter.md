# Hub-and-Spoke-IR vs. chirurgischer AST-Rewriter

:::tldr
- **Ziel** | $N(N-1) = 42$ anfällige paarweise Framework-Brücken durch $2N = 14$ SynOP-Hub-Speichen ersetzen und dabei dynamischen Host-Kontrollfluss bewahren.
- **Pipeline** | `transpile_code(mode="auto")` -> `has_dynamic_control_flow()` -> statische kanonische IR (`DialectVerifier` + `WeightTranslator` + `HubOracle`) oder chirurgischer `SourceRewriter` (`RewriteRegistry`, 58 `CanonicalOpKey`s).
- **Garantie** | `#![forbid(unsafe_code)]` in ganz `synop-translate`, null stille In-Place- oder RNG-Korruption und Single-Source-of-Truth-Symbolabbildung über alle 7 `FrameworkDialect`-Varianten.
:::

---

## 1. Warum `N -> SynOP -> N` paarweise Brücken schlägt

`PyTorch`, `HuggingFace`, `JAX/Flax Linen`, `JAX/Flax NNX`, `Pure JAX`, `SynOP Python` und `SynOP Rust` direkt miteinander zu verbinden, erfordert $N(N-1) = 42$ maßgeschneiderte Übersetzer für $N = 7$ Dialekte. Jede neue Op, Layout-Regel oder RNG-Konvention vervielfacht den Wartungsaufwand über die gesamte Matrix.

SynOP leitet jede Übersetzung über einen kanonischen Hub (`2N = 14` Speichen). Jeder Dialekt implementiert ausschließlich die Einlesung in den Hub und die Ausgabe aus ihm heraus.

:::cards
@card [HUB-DIALEKTE] 7 `FrameworkDialect`-Varianten (`ir.rs`)
Vereint `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx` und `JaxPure`. Ein achter Dialekt fügt 2 Speichen statt 14 paarweiser Kanten hinzu.

@card [STATISCHER PFAD] Kanonische IR (`verifier.rs`, `weights.rs`, `oracle.rs`)
Übersetzt reine Feed-Forward-Graphen in `SynopCanonicalModel`. Führt `DialectVerifier` zur Bereinigung von In-Place-Ops und Anhebung zustandsbehafteter RNGs, `WeightTranslator` für exakte Layout-Umsortierung und `HubOracle` für CPU-`f64`-akkumulierte Zertifizierung aus.

@card [DYNAMISCHER PFAD] Chirurgischer `SourceRewriter` (`rewriter.rs`, `source_rewriter.py`)
Bewahrt Host-`if`/`elif`/`else`, `for`, `while`, `ModuleList`, KV-Cache-Verzweigungen und `tuple`/`dict`-Rückgaben direkt im Quell-AST. Schreibt nur Framework-Symbole über die Rust-`RewriteRegistry`-SSOT um.

@card [REGISTRY] 58 `CanonicalOpKey`-Einträge (`rewriter.rs`)
Bildet Layer, Aktivierungen, Mathe-Ops, Reduktionen, Shape-Ops, `OpSdpa`/`OpEinsum`, zustandsbehaftete RNGs (`OpRandn`/`OpRand`) und In-Place-Mutationen (`InPlaceAdd`..`InPlaceSigmoid`) auf stabile `synop::<category>::<name>`-Schlüssel ab.
:::

```mermaid
flowchart TD
    subgraph IN["Quelldialekte (N = 7 Speichen rein)"]
        SRC_PT["PyTorch / HuggingFace"]:::copper
        SRC_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
        SRC_SY["SynOP Python / SynOP Rust"]:::copper
    end

    subgraph HUB["Zentraler SynOP-Hub (synop-translate)"]
        MODE{"mode=&quot;auto&quot;<br/>has_dynamic_control_flow()"}:::teal
        IR["Statische kanonische IR<br/>SynopCanonicalModel"]:::teal
        VER["DialectVerifier<br/>In-Place bereinigen + RNG anheben"]:::teal
        WT["WeightTranslator<br/>Exakter Layout-Remap-Plan"]:::teal
        ORA["HubOracle<br/>PhiloxRng + f64-Golden-Zertifikat"]:::teal
        RW["SourceRewriter + RewriteRegistry<br/>58 CanonicalOpKey-Regeln"]:::copper
    end

    subgraph OUT["Zieldialekte (N = 7 Speichen raus)"]
        TGT["Jedes der 7 FrameworkDialect-Ziele<br/>+ Weight-Remap-Skript"]:::teal
    end

    SRC_PT --> MODE
    SRC_JX --> MODE
    SRC_SY --> MODE

    MODE -->|"False (statischer DAG)"| IR
    IR --> VER --> WT --> ORA --> TGT
    MODE -->|"True (if/for/while/ModuleList)"| RW --> TGT
```

---

## 2. Paarweise Brücken vs. Hub-and-Spoke `mode="auto"`

Direkte `A -> B`-Konverter duplizieren semantische Regeln für Broadcasting, Gewichtstransposition und PRNG-Durchreichung über jedes Paar hinweg. Noch schlimmer: Wer dynamische Modelle mit KV-Cache-Verzweigungen oder MoE-Routing in einen flachen statischen Graphen presst, verliert den Host-Kontrollfluss.

`mode="auto"` löst beide Probleme an der Grenze. Statische Module werden zur vollständigen SSA-Prüfung und Oracle-Ausführung auf die kanonische IR abgesenkt; dynamische Module durchlaufen ein chirurgisches AST-Rewriting, das den Kontrollfluss unberührt lässt.

:::compare
@col bad Paarweise `N(N-1)`-Brücken / erzwungenes Glätten
- Erfordert `42` separate Konverter für `7` Dialekte; jeder neue Dialekt braucht `14` neue Brücken.
- Dupliziert Korrekturen für In-Place-Mutationen, RNG-Schlüsselweitergabe und Layout-Transpositionen zwischen Paaren.
- Das Glätten von `if`/`for`/`while` oder MoE-Routing in einen statischen DAG verwirft Verzweigungsstruktur und Hilfsmethoden.
- Bietet keine gemeinsame kanonische Referenz zur Prüfung numerischer Äquivalenz zwischen Frameworks.

@col good SynOP-Hub `2N`-Speichen + `mode="auto"`
- Pflegt `14` Hub-Speichen (`7` Ingest + `7` Emit), gesteuert von einem einzigen `SynopCanonicalModel` und einer `RewriteRegistry`.
- `DialectVerifier::purify_and_verify` bereinigt In-Place-Ops automatisch und hebt zustandsbehaftete RNGs einmalig am Hub an.
- `has_dynamic_control_flow` leitet komplexe ASTs (`if`, `for`, `while`, `ModuleList`, Mehrfach-Rückgaben) an den `SourceRewriter` weiter.
- `HubOracle::certify_model_hub` führt reine Rust-`f64`-akkumulierte Golden-Checks mit `NormChecker` und `GradientChecker` aus.
:::

---

## 3. Wie `mode="auto"` jeden Pfad zuordnet

`transpile_code` parst den Python-Quell-AST und untersucht ihn mit `has_dynamic_control_flow`. Jedes Vorkommen von `If`, `For`, `While`, `IfExp`, `Try`, `Break`, `Continue`, Comprehensions, `ModuleList`/`Sequential` oder `tuple`/`dict`/`list`-Rückgaben schaltet die Ausführung auf `rewrite` um.

Andernfalls wählt es `canonical`, überführt das Modul in `SynopCanonicalModel`-JSON und führt die Rust-Hub-Pipeline aus. Aufrufer können jeden Pfad weiterhin explizit mit `mode="canonical"` oder `mode="rewrite"` erzwingen.

```mermaid
sequenceDiagram
    autonumber
    participant User as Aufrufer
    participant Facade as transpile_code(mode="auto")
    participant AST as has_dynamic_control_flow()
    participant Hub as Rust-Hub (synop-translate)
    participant RW as SourceRewriter (AST)

    User->>Facade: transpile_code(source, target, mode="auto")
    Facade->>AST: ast.parse(source)
    alt Statischer DAG (kein dynamischer Kontrollfluss)
        AST-->>Facade: False -&gt; selected_mode = "canonical"
        Facade->>Hub: ingest_python_source_json() -&gt; transpile_ir_json()
        Hub->>Hub: DialectVerifier::purify_and_verify()
        Hub->>Hub: WeightTranslator::build_remap_plan()
        opt certify_hub = True
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: Zielcode + IR-JSON + WeightRemapPlan
    else Dynamischer Kontrollfluss erkannt
        AST-->>Facade: True -&gt; selected_mode = "rewrite"
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: RewriteRegistry abfragen (58 CanonicalOpKey-Regeln)
        Hub-->>RW: TargetRewriteRule + kwargs + Bereinigung
        RW-->>Facade: Umgeschriebener Code + Diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

:::steps
#### 1. Quell-Kontrollfluss parsen und klassifizieren
`transpile_code` akzeptiert `"auto"`, `"canonical"` oder `"rewrite"`. Unter `"auto"` durchläuft `has_dynamic_control_flow(source)` den Baum aus `ast.parse(source)`, um Verzweigungen, Schleifen, Comprehensions, Container-Module oder Mehrfach-Rückgaben zu erkennen.

#### 2. Kanonischer Pfad: auf `SynopCanonicalModel` absenken
Statische Module rufen `ingest_python_source_json` auf und übergeben den kanonischen JSON-Graphen an `_core_translate.transpile_ir_json`. Jede Op und Shape lebt in einer einzigen dialektneutralen IR.

#### 3. Bereinigen, Gewichte umsortieren und zertifizieren
`DialectVerifier::purify_and_verify` wandelt `GraphOp::InPlaceFlagged`-Knoten in reines SSA um und hebt zustandsbehaftete RNGs an. `WeightTranslator::build_remap_plan` berechnet formgeprüfte Transpositionen und Key-Remaps, und `HubOracle` zertifiziert Ausgaben per `PhiloxRng`-Initialisierung.

#### 4. Rewrite-Pfad: chirurgischer AST-Ersatz über `RewriteRegistry`
Dynamische Module durchlaufen `SourceRewriter`, das Host-Kontrollfluss, Klassenmethoden und Rückgabe-Tupel unangetastet lässt. Jeder Framework-Aufruf oder jede In-Place-Tensormethode wird über einen `CanonicalOpKey` in der Rust-`RewriteRegistry` aufgelöst, bevor der Zieldialekt-Aufruf ausgegeben wird.

#### 5. Einheitliches `MigrationReceipt` ausgeben
Beide Pfade liefern ein `MigrationReceipt` mit Zielcode, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, Warnungen und Prüfmetadaten zurück. Der Rewrite-Pfad erfasst zusätzlich ein einheitliches `diff` und ein stellenweises `rewrite_log`.
:::

---

## 4. `RewriteRegistry`-Kategorien und Kernsymbole

:::details 58 `CanonicalOpKey`-Kategorien (`crates/synop-translate/src/rewriter.rs`)
| Kategorie | Anzahl | Repräsentative `CanonicalOpKey`-Varianten |
| :--- | :--- | :--- |
| Layer / Container | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| Aktivierungen | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| Arithmetik &amp; elementweise Ops | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| Reduktionen | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| Shape &amp; Tensorkonstruktion | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| Attention / Kontraktion | 2 | `OpSdpa`, `OpEinsum` |
| Zustandsbehaftete RNG (angehoben) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| In-Place-Mutationen (bereinigt) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **Gesamt** | **58** | `ALL_CANONICAL_REWRITE_OPS` (`synop::<category>::<name>`) |
:::

:::details Matrix der Kernsymbole in `synop-translate`
| Symbol | Modul | Rolle / Garantie |
| :--- | :--- | :--- |
| `FrameworkDialect` | `crates/synop-translate/src/ir.rs` | Enum aller 7 Quell-/Zieldialekte rund um den Hub. |
| `DialectVerifier` | `crates/synop-translate/src/verifier.rs` | Bereinigt In-Place-Ops automatisch zu SSA, hebt RNG-Schlüssel an und prüft IR-Invarianten. |
| `WeightTranslator` | `crates/synop-translate/src/weights.rs` | Erstellt und führt überlaufgeprüfte `WeightRemapPlan`-Pläne mit Endlichkeits-Guards aus. |
| `HubOracle` | `crates/synop-translate/src/oracle.rs` | Reines Rust-`f64`-akkumuliertes Golden-Forward-Oracle und `NormChecker`/`GradientChecker`-Zertifizierer. |
| `EquivalenceVerifier` | `crates/synop-translate/src/oracle.rs` | Elementweise `(rtol, atol)`- und Kosinus-Ähnlichkeitsprüfung zwischen Frameworks. |
| `RewriteRegistry` | `crates/synop-translate/src/rewriter.rs` | Rust-SSOT zur Abbildung von 58 `CanonicalOpKey`s auf alle 7 Zieldialekte. |
| `has_dynamic_control_flow` | `python/synop/translate/source_rewriter.py` | AST-Klassifizierer, der `mode="auto"` zwischen kanonischer IR und Rewrite-Pfad steuert. |
| `transpile_code` | `python/synop/translate/transpiler.py` | Öffentliche Fassade, die für beide Modi ein `MigrationReceipt` zurückgibt. |
:::
