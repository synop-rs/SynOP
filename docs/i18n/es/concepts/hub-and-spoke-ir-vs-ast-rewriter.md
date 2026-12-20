# IR *hub-and-spoke* vs. reescritor AST quirúrgico

:::tldr
- **Objetivo** | Reemplazar $N(N-1) = 42$ frágiles puentes por pares entre frameworks con $2N = 14$ radios del hub de SynOP, preservando intacto el flujo de control dinámico del host.
- **Pipeline** | `transpile_code(mode="auto")` -> `has_dynamic_control_flow()` -> IR canónica estática (`DialectVerifier` + `WeightTranslator` + `HubOracle`) o `SourceRewriter` quirúrgico (`RewriteRegistry`, 58 `CanonicalOpKey`).
- **Garantía** | `#![forbid(unsafe_code)]` en todo `synop-translate`, cero corrupción silenciosa *in-place* o de RNG y mapeo de símbolos desde una única fuente de verdad en las 7 variantes de `FrameworkDialect`.
:::

---

## 1. Por qué `N -> SynOP -> N` supera a los puentes por pares

Conectar directamente `PyTorch`, `HuggingFace`, `JAX/Flax Linen`, `JAX/Flax NNX`, `Pure JAX`, `SynOP Python` y `SynOP Rust` exige $N(N-1) = 42$ traductores a medida para $N = 7$ dialectos. Cada nueva operación, regla de disposición o convención de RNG multiplica el mantenimiento en toda la matriz.

SynOP enruta cada traducción a través de un único hub canónico (`2N = 14` radios). Cada dialecto solo implementa la ingesta hacia el hub y la emisión desde él.

:::cards
@card [HUB DIALECTS] 7 variantes de `FrameworkDialect` (`ir.rs`)
Unifica `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx` y `JaxPure`. Añadir un octavo dialecto agrega 2 radios en lugar de 14 aristas por pares.

@card [STATIC PATH] IR canónica (`verifier.rs`, `weights.rs`, `oracle.rs`)
Reduce grafos *feed-forward* puros a `SynopCanonicalModel`. Ejecuta `DialectVerifier` para purificar ops *in-place* y elevar RNG con estado, `WeightTranslator` para remapeo exacto de disposiciones y `HubOracle` para certificación en CPU acumulada en `f64`.

@card [DYNAMIC PATH] `SourceRewriter` quirúrgico (`rewriter.rs`, `source_rewriter.py`)
Preserva `if`/`elif`/`else`, `for`, `while`, `ModuleList`, ramas de caché KV y retornos `tuple`/`dict` del host directamente en el AST fuente. Reescribe solo símbolos del framework mediante la SSOT `RewriteRegistry` en Rust.

@card [REGISTRY] 58 entradas `CanonicalOpKey` (`rewriter.rs`)
Mapea capas, activaciones, ops matemáticas, reducciones, ops de forma, `OpSdpa`/`OpEinsum`, RNG con estado (`OpRandn`/`OpRand`) y mutaciones *in-place* (`InPlaceAdd`..`InPlaceSigmoid`) bajo claves estables `synop::<category>::<name>`.
:::

```mermaid
flowchart TD
    subgraph IN["Dialectos fuente (N = 7 radios de entrada)"]
        SRC_PT["PyTorch / HuggingFace"]:::copper
        SRC_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
        SRC_SY["SynOP Python / SynOP Rust"]:::copper
    end

    subgraph HUB["Hub central de SynOP (synop-translate)"]
        MODE{"mode=&quot;auto&quot;<br/>has_dynamic_control_flow()"}:::teal
        IR["IR canónica estática<br/>SynopCanonicalModel"]:::teal
        VER["DialectVerifier<br/>Purifica In-Place + eleva RNG"]:::teal
        WT["WeightTranslator<br/>Plan exacto de remapeo de disposición"]:::teal
        ORA["HubOracle<br/>PhiloxRng + cert. dorada f64"]:::teal
        RW["SourceRewriter + RewriteRegistry<br/>58 reglas CanonicalOpKey"]:::copper
    end

    subgraph OUT["Dialectos destino (N = 7 radios de salida)"]
        TGT["Cualquiera de los 7 destinos FrameworkDialect<br/>+ script de remapeo de pesos"]:::teal
    end

    SRC_PT --> MODE
    SRC_JX --> MODE
    SRC_SY --> MODE

    MODE -->|"False (DAG estático)"| IR
    IR --> VER --> WT --> ORA --> TGT
    MODE -->|"True (if/for/while/ModuleList)"| RW --> TGT
```

---

## 2. Puentes por pares vs. *hub-and-spoke* `mode="auto"`

Los convertidores directos `A -> B` duplican reglas semánticas de *broadcasting*, transposición de pesos y paso de claves PRNG en cada par. Peor aún, forzar modelos dinámicos con ramificación de caché KV o enrutamiento MoE en un grafo estático plano elimina el flujo de control del host.

`mode="auto"` resuelve ambos problemas en la frontera. Los módulos estáticos bajan a la IR canónica para verificación SSA completa y ejecución del oráculo; los módulos dinámicos pasan por reescritura AST quirúrgica que conserva intacto el flujo de control.

:::compare
@col bad Puentes por pares `N(N-1)` / aplanamiento forzado
- Exige `42` convertidores separados para `7` dialectos; cada nuevo dialecto requiere `14` puentes nuevos.
- Duplica correcciones de mutación *in-place*, gestión de claves RNG y transposiciones de disposición entre pares.
- Aplanar `if`/`for`/`while` o enrutamiento MoE en un DAG estático descarta la estructura de ramas y los métodos auxiliares.
- No ofrece ninguna referencia dorada canónica compartida para verificar equivalencia numérica entre frameworks.

@col good Hub SynOP de `2N` radios + `mode="auto"`
- Mantiene `14` radios de hub (`7` ingesta + `7` emisión) regidos por un único `SynopCanonicalModel` y `RewriteRegistry`.
- `DialectVerifier::purify_and_verify` purifica automáticamente ops *in-place* y eleva RNG con estado una sola vez en el hub.
- `has_dynamic_control_flow` dirige ASTs complejos (`if`, `for`, `while`, `ModuleList`, retornos múltiples) a `SourceRewriter`.
- `HubOracle::certify_model_hub` ejecuta comprobaciones doradas en Rust puro acumuladas en `f64` con `NormChecker` y `GradientChecker`.
:::

---

## 3. Cómo `mode="auto"` despacha cada ruta

`transpile_code` analiza el AST del código fuente Python y lo inspecciona con `has_dynamic_control_flow`. Cualquier presencia de `If`, `For`, `While`, `IfExp`, `Try`, `Break`, `Continue`, comprensiones, `ModuleList`/`Sequential` o retornos `tuple`/`dict`/`list` cambia la ejecución a `rewrite`.

De lo contrario, selecciona `canonical`, reduce el módulo a JSON de `SynopCanonicalModel` y ejecuta el pipeline del hub en Rust. Los llamadores aún pueden forzar explícitamente cualquiera de las dos rutas con `mode="canonical"` o `mode="rewrite"`.

```mermaid
sequenceDiagram
    autonumber
    participant User as Llamador
    participant Facade as transpile_code(mode="auto")
    participant AST as has_dynamic_control_flow()
    participant Hub as Hub Rust (synop-translate)
    participant RW as SourceRewriter (AST)

    User->>Facade: transpile_code(source, target, mode="auto")
    Facade->>AST: ast.parse(source)
    alt DAG estático (sin flujo de control dinámico)
        AST-->>Facade: False -&gt; selected_mode = "canonical"
        Facade->>Hub: ingest_python_source_json() -&gt; transpile_ir_json()
        Hub->>Hub: DialectVerifier::purify_and_verify()
        Hub->>Hub: WeightTranslator::build_remap_plan()
        opt certify_hub = True
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: Código destino + JSON IR + WeightRemapPlan
    else Flujo de control dinámico detectado
        AST-->>Facade: True -&gt; selected_mode = "rewrite"
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: Consulta RewriteRegistry (58 reglas CanonicalOpKey)
        Hub-->>RW: TargetRewriteRule + kwargs + purificación
        RW-->>Facade: Código reescrito + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

:::steps
#### 1. Analizar y clasificar el flujo de control fuente
`transpile_code` acepta `"auto"`, `"canonical"` o `"rewrite"`. Bajo `"auto"`, `has_dynamic_control_flow(source)` recorre `ast.parse(source)` para detectar ramas, bucles, comprensiones, módulos contenedores o retornos de múltiples valores.

#### 2. Ruta canónica: reducir a `SynopCanonicalModel`
Los módulos estáticos llaman a `ingest_python_source_json` y pasan el grafo JSON canónico a `_core_translate.transpile_ir_json`. Cada operación y forma vive en una única IR neutral respecto al dialecto.

#### 3. Purificar, remapear pesos y certificar
`DialectVerifier::purify_and_verify` convierte nodos `GraphOp::InPlaceFlagged` a SSA puro y eleva RNG con estado. `WeightTranslator::build_remap_plan` calcula transposiciones y remapeos de claves con verificación de forma, y `HubOracle` certifica salidas mediante inicialización `PhiloxRng`.

#### 4. Ruta de reescritura: reemplazo AST quirúrgico mediante `RewriteRegistry`
Los módulos dinámicos pasan por `SourceRewriter`, que deja intactos el flujo de control del host, los métodos de clase y las tuplas de retorno. Cada llamada de framework o método tensorial *in-place* se resuelve a una `CanonicalOpKey` dentro del `RewriteRegistry` en Rust antes de emitir la llamada del dialecto destino.

#### 5. Emitir `MigrationReceipt` unificado
Ambas rutas devuelven un `MigrationReceipt` que contiene el código destino, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, advertencias y metadatos de verificación. La ruta de reescritura registra adicionalmente un `diff` unificado y un `rewrite_log` por sitio.
:::

---

## 4. Categorías de `RewriteRegistry` y símbolos principales

:::details 58 categorías `CanonicalOpKey` (`crates/synop-translate/src/rewriter.rs`)
| Categoría | Cantidad | Variantes representativas de `CanonicalOpKey` |
| :--- | :--- | :--- |
| Capas / Contenedores | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| Activaciones | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| Aritmética y elemento a elemento | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| Reducciones | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| Forma y construcción de tensores | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| Atención / Contracción | 2 | `OpSdpa`, `OpEinsum` |
| RNG con estado (elevado) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| Mutaciones *in-place* (purificadas) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **Total** | **58** | `ALL_CANONICAL_REWRITE_OPS` (`synop::<category>::<name>`) |
:::

:::details Matriz de símbolos principales de `synop-translate`
| Símbolo | Módulo | Rol / Garantía |
| :--- | :--- | :--- |
| `FrameworkDialect` | `crates/synop-translate/src/ir.rs` | Enum de los 7 dialectos fuente/destino que orbitan el hub. |
| `DialectVerifier` | `crates/synop-translate/src/verifier.rs` | Purifica automáticamente ops *in-place* a SSA, eleva claves RNG y verifica invariantes IR. |
| `WeightTranslator` | `crates/synop-translate/src/weights.rs` | Construye y ejecuta `WeightRemapPlan` con verificación de desbordamiento y guardas de finitud. |
| `HubOracle` | `crates/synop-translate/src/oracle.rs` | Oráculo *forward* dorado acumulado en `f64` en Rust puro y certificador `NormChecker`/`GradientChecker`. |
| `EquivalenceVerifier` | `crates/synop-translate/src/oracle.rs` | Comprobación elemento a elemento `(rtol, atol)` y similitud de coseno entre frameworks. |
| `RewriteRegistry` | `crates/synop-translate/src/rewriter.rs` | SSOT en Rust que mapea 58 `CanonicalOpKey` en los 7 dialectos destino. |
| `has_dynamic_control_flow` | `python/synop/translate/source_rewriter.py` | Clasificador AST que guía `mode="auto"` entre las rutas de IR canónica y reescritura. |
| `transpile_code` | `python/synop/translate/transpiler.py` | Fachada pública que devuelve un `MigrationReceipt` para ambos modos. |
:::
