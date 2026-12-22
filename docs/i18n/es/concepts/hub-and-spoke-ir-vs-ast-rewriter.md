# IR *Hub-and-Spoke* vs reescritor AST quirúrgico

:::tldr
- **Problema que resuelve** | Traducir directamente 1 a 1 entre $N = 7$ dialectos (PyTorch, HuggingFace, JAX Flax Linen/NNX/Pure, SynOP, etc.) obliga a mantener $N(N-1) = 42$ puentes. Además, forzar la conversión de código dinámico con ramas de caché KV, enrutamiento MoE o bucles `for`/`while` hacia un grafo estático plano destruye el flujo de control original.
- **Diseño unificado** | `synop-translate` enruta todas las conversiones por un hub central (`2N = 14` radios); `transpile_code(mode="auto")` bifurca automáticamente los DAG estáticos hacia el **IR canónico (`SynopCanonicalModel` + `DialectVerifier` + `WeightTranslator` + `HubOracle`)** y los flujos de control dinámicos hacia el **`SourceRewriter` quirúrgico (`RewriteRegistry`, 58 claves `CanonicalOpKey`)**.
- **Soporte de ejecución e idiomas** | `#![forbid(unsafe_code)]` en todo `synop-translate`, soporte para 20 familias de modelos HuggingFace (`HfIngest`), certificación con oráculo de acumulación `f64` en Rust puro y paridad en **6 lenguajes de desarrollo: Rust, Python, TypeScript, C99/C++20, C#/Unity y Java 23**.
:::

---

## 1. Términos clave previos

- **Traducción *Hub-and-Spoke***: En lugar de conectar directamente el framework $A \to B$, eleva todos los dialectos de entrada a una **única representación intermedia neutral (Hub: `SynopCanonicalModel`)** y desde ahí emite hacia el dialecto destino. Al añadir un nuevo dialecto solo se agregan **2 radios (1 de entrada + 1 de salida)**.
- **Dialecto (`FrameworkDialect`)**: Conjunto de sintaxis y convenciones de cada framework para expresar el mismo modelo de deep learning. SynOP trata como dialectos de primera clase a `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx` y `JaxPure`.
- **Purificación *in-place* (*In-Place Purification*)**: Operaciones como `x.add_(y)` o `relu_(x)` en PyTorch que sobrescriben memoria existente entran en conflicto con la retropropagación en frameworks funcionales (JAX) y grafos SSA. `DialectVerifier` las convierte automáticamente en operaciones SSA puras (`purified`) que devuelven un nuevo valor.
- **Elevación de RNG (*Stateful RNG Lifting*)**: Transformación que eleva el estado aleatorio global implícito de PyTorch (`torch.randn`) a la convención de paso explícito de claves de JAX/SynOP (`PhiloxRng` / `PRNGKey`) para preservar la reproducibilidad determinista.
- **Reescritor AST quirúrgico (*Surgical AST Rewriter*)**: En vez de aplanar todo el código a un grafo estático y regenerarlo desde cero, conserva intacta la estructura `if`/`for`/`while`/métodos auxiliares/tuplas de retorno del AST original y **sustituye únicamente los símbolos del framework y las convenciones de argumentos**.

---

## 2. Problemas que ocurren y cómo los resuelve SynOP

La migración de modelos entre frameworks suele romperse por tres razones principales:

1. **Explosión $O(N^2)$ en el mantenimiento de puentes**: Conectar por pares 7 dialectos produce 42 traductores, duplicando en cada par las reglas de transposición de pesos (`OIHW ↔ HWIO`), división de `fused QKV` y conversión interleave/half de `RoPE`.
2. **Pérdida del flujo de control dinámico**: Trazar a la fuerza hacia un DAG puramente estático un código real con ramas de caché KV, enrutamiento MoE, bucles sobre `ModuleList` o múltiples valores de retorno (`tuple`/`dict`) evapora la lógica condicional.
3. **Desajustes numéricos sin verificar**: Incluso cuando la sintaxis luce correcta, una sola transposición errónea o una regla de *in-place*/RNG desalineada desvía silenciosamente las salidas.

SynOP lo resuelve mediante la **doble ruta + certificación de oráculo central** de `synop-translate`:
- **Modelos estáticos / configuraciones HuggingFace**: Los eleva al hub `SynopCanonicalModel` y aplica una sola vez el pipeline `DialectVerifier` (purificación *in-place* y elevación RNG) → `WeightTranslator` (`WeightRemapPlan`: `OIHW↔HWIO`, división/fusión `QKV`, layout `RoPE`) → `HubOracle` (validación dorada `PhiloxRng` acumulada en `f64`).
- **Modelos con flujo de control dinámico**: Cuando `has_dynamic_control_flow()` detecta bifurcaciones, bucles, comprensiones, `ModuleList` o múltiples retornos, delega en `SourceRewriter`, que conserva la estructura original y reemplaza únicamente símbolos usando las reglas de `RewriteRegistry` en Rust (SSOT de 58 `CanonicalOpKey`).

---

## 3. Arquitectura principal

:::cards
- **7 `FrameworkDialect` (`ir.rs`)** | Integra `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure` junto con `HfIngest` (ingesta de `config.json` de 20 familias de modelos HF)
- **Pipeline de hub estático (`verifier.rs`, `weights.rs`, `oracle.rs`)** | `DialectVerifier::purify_and_verify`, `WeightTranslator::build_remap_plan` (transposición, división QKV, conversión RoPE) y `HubOracle::certify_model_hub` (acumulación `f64` en Rust puro + `NormChecker`/`GradientChecker`)
- **`SourceRewriter` quirúrgico (`rewriter.rs`)** | Preserva `if`/`elif`/`else`/`for`/`while`/`ModuleList`/retornos múltiples y sustituye solo símbolos y argumentos nombrados (`KwargProjection`) mediante la SSOT de 58 `CanonicalOpKey`
- **`SynopTranslationHub::weave_all`** | Genera simultáneamente código para múltiples dialectos destino, scripts de remapeo de pesos (`to_python_script`) y un recibo de validación (`HubTranslationReceipt`) desde un único modelo canónico o configuración HF
:::

```mermaid
flowchart TD
    IN_PT["PyTorch / HuggingFace (20 config)"]:::copper
    IN_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
    IN_SY["SynOP Python / SynOP Rust"]:::copper
    MODE["mode=auto: has_dynamic_control_flow()"]:::teal
    IR["Hub estático: SynopCanonicalModel"]:::teal
    VER["DialectVerifier: purificación in-place + elevación RNG"]:::teal
    WT["WeightTranslator: remapeo OIHW/QKV/RoPE"]:::teal
    ORA["HubOracle: certificación con oráculo dorado f64"]:::teal
    RW["SourceRewriter + RewriteRegistry (SSOT de 58 claves)"]:::copper
    OUT["Código de 7 dialectos destino + WeightRemapPlan"]:::slate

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

## 4. Diferencia frente a enfoques tradicionales

:::compare
- **Puentes directos 1:1 `N(N-1)` / aplanamiento forzado** | Requiere mantener `42` traductores para `7` dialectos y añadir `14` nuevos puentes por cada dialecto adicional. Al aplanar a la fuerza ramas y bucles dinámicos en un grafo estático, desaparecen los métodos auxiliares y el flujo de control.
- **Hub `2N` radios de SynOP + `mode="auto"`** | Solo mantiene `14` radios (`7` de entrada + `7` de salida). Los DAG estáticos pasan por el IR canónico y la certificación numérica de `HubOracle`, mientras que el flujo de control dinámico preserva la estructura del AST original mediante `SourceRewriter`.
:::

---

## 5. Flujo de ejecución y mapeo en 6 lenguajes de desarrollo

:::steps
1. **Detección de modo**: `transpile_code(source, target, mode="auto")` ejecuta `ast.parse(source)` y verifica con `has_dynamic_control_flow()` si existen `If`, `For`, `While`, `IfExp`, `Try`, `ModuleList`, comprensiones o retornos múltiples.
2. **Ruta estática (`canonical`)**: Si no hay flujo de control dinámico, desciende a `SynopCanonicalModel`, ejecuta `DialectVerifier::purify_and_verify()` → `WeightTranslator::build_remap_plan()` → opcionalmente `HubOracle::certify_model_hub()` y emite el dialecto destino con `CodeEmitter`.
3. **Ruta dinámica (`rewrite`)**: Si detecta flujo de control dinámico, `SourceRewriter` consulta en Rust `RewriteRegistry` las reglas de `CanonicalOpKey` (58 tipos) y el mapeo de argumentos, sustituye únicamente llamadas y métodos *in-place* en el AST original y genera un `diff` unificado y un `rewrite_log`.
4. **Devolución de recibo**: Ambas rutas devuelven un `MigrationReceipt` con el código destino, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, advertencias y métricas de validación.
5. **Invocación equivalente en 6 lenguajes**: `SynopTranslationHub`, `HfIngest`, `RewriteRegistry`, `WeightTranslator` y `HubOracle` son accesibles vía C99 ABI (`synop_c_translate.h`) desde **Rust, Python (`synop.translate`), TypeScript (`synop-node`), C99/C++20 (`synop/translate.hpp`), C#/Unity (`SynOP.Translate`) y Java 23 (`rs.synop.translate`)**.
:::

```mermaid
sequenceDiagram
    autonumber
    participant User as Llamador
    participant Facade as transpile_code(mode=auto)
    participant AST as has_dynamic_control_flow
    participant Hub as Hub Rust (synop-translate)
    participant RW as SourceRewriter

    User->>Facade: transpile_code(source, target, mode=auto)
    Facade->>AST: ast.parse(source)
    alt DAG estático
        AST-->>Facade: False (canonical)
        Facade->>Hub: ingest -> purify_and_verify -> build_remap_plan
        opt certify_hub
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: Código destino + JSON IR + WeightRemapPlan
    else Flujo de control dinámico detectado
        AST-->>Facade: True (rewrite)
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: Consulta RewriteRegistry (58 CanonicalOpKey)
        Hub-->>RW: TargetRewriteRule + reglas de purificación
        RW-->>Facade: Código reescrito + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

---

## 6. Limitaciones actuales y precauciones

- **Lenguaje de entrada del reescritor AST**: `has_dynamic_control_flow()` y `SourceRewriter` operan actualmente sobre código fuente basado en el **AST de Python**. El código de modelo en Rust puro entra y sale mediante la ruta del IR canónico `SynopCanonicalModel` (`emitter.rs`).
- **Tratamiento de operaciones personalizadas no registradas**: Las extensiones personalizadas C++/CUDA ausentes de las 58 `CanonicalOpKey` de `RewriteRegistry` no se sustituyen automáticamente; se conserva la llamada original y se anota en la lista de advertencias de `MigrationReceipt`.
- **Alcance de la certificación `HubOracle`**: La ruta del IR canónico certifica directamente la equivalencia numérica con `EquivalenceVerifier`/`HubOracle` en Rust puro con acumulación `f64`, mientras que en la ruta de reescritura AST dinámica conviene ejecutar ambos frameworks tras la conversión y contrastar sus salidas.

---

:::details Especificación de implementación (58 `CanonicalOpKey` y símbolos clave de `synop-translate`)

| Categoría | Cantidad | Claves `CanonicalOpKey` principales (`rewriter.rs`) |
| :--- | :---: | :--- |
| Capas / Contenedores | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| Funciones de activación | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| Aritmética y elemento a elemento | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| Operaciones de reducción | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| Forma y creación de tensores | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| Atención / Contracción | 2 | `OpSdpa`, `OpEinsum` |
| RNG con estado (elevación) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| Mutaciones *in-place* (purificación) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **Total** | **58** | SSOT `synop::<category>::<name>` |

| Símbolo clave | Módulo | Rol y garantías |
| :--- | :--- | :--- |
| `FrameworkDialect` / `SynopCanonicalModel` | `ir.rs` | 7 dialectos e IR canónico neutral respecto al dialecto |
| `HfIngest` | `hf_ingest.rs` | Ingesta de `config.json` para 20 familias de modelos HuggingFace |
| `DialectVerifier` | `verifier.rs` | Purificación SSA *in-place*, elevación de claves RNG y validación de invariantes IR |
| `WeightTranslator` | `weights.rs` | Remapeo de layout `OIHW↔HWIO`, división/fusión `fused QKV` y `RoPE` |
| `HubOracle` / `EquivalenceVerifier` | `oracle.rs` | Oráculo de acumulación `f64` en Rust puro y validación `(rtol, atol)`/similitud coseno |
| `RewriteRegistry` | `rewriter.rs` | SSOT de 58 `CanonicalOpKey` → `TargetRewriteRule` para 7 dialectos |
| `SynopTranslationHub::weave_all` | `lib.rs` | Generación simultánea multi-dialecto desde una sola fuente |
:::
