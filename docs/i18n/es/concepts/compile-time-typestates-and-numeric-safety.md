# Separación de estados tensoriales y contención de propagación de `NaN`/`Inf`

:::tldr
- **Problema que resuelve** | Valores no computables (`NaN`) o infinitos (`Inf`) que se propagan a los pesos y a los momentos de `AdamW` (`m`, `v`), arruinando todo el entrenamiento.
- **Ruta de ejecución** | Entrada sin verificar (`Unverified`) -> segura para máscara (`MaskSafe`) / totalmente finita (`Finite`) -> bandera de fallo de 4 bytes -> gradientes verificados (`VerifiedGrads`) -> `step_verified`
- **Coste en ejecución** | Memoria adicional de la distinción de estados: `0 B`; en lugar de detener la GPU en cada operación, se valida una sola vez en el límite del paso.
:::

---

## 1. Términos clave que conviene conocer

Antes de avanzar, resumimos el significado exacto de los términos técnicos y por qué surgen.

- **`NaN` (Not a Number, valor no numérico)**: resultado de coma flotante matemáticamente indefinido, como `0 / 0`, `√(-1)` o `Inf - Inf`. Una vez generado, cualquier suma o multiplicación con números normales sigue produciendo `NaN`.
- **`Inf` (`+Inf` / `-Inf`, infinito)**: desbordamiento (*overflow*) por encima del valor máximo representable en `f32` (aprox. `3.4 × 10^38`) que produce `+Inf`, o divergencia negativa como `log(0)` que produce `-Inf`. En atención se introduce `-Inf` de forma intencional en la máscara para ocultar tokens futuros.
- **`FFI` (Foreign Function Interface, interfaz de funciones externas)**: frontera desde la cual otros lenguajes como Python, C++, C# o Java invocan directamente funciones del motor SynOP escrito en Rust. Al cruzar reglas de lenguajes distintos, la verificación de tipos se relaja y es fácil que entren arreglos sin validar o valores corruptos.
- **Sincronización host-dispositivo**: operación en la que la CPU (host) se detiene a esperar que la GPU (dispositivo) termine sus cálculos para leer el resultado. Si se ejecuta en cada operación, el *pipeline* de la GPU se interrumpe continuamente y el rendimiento cae drásticamente.
- **Momentos del optimizador (`m`, `v`)**: búferes donde optimizadores como `AdamW` acumulan la media (`m`) y la media cuadrática (`v`) de los gradientes pasados. Si entra un solo `NaN` en ellos, todas las actualizaciones posteriores de los pesos quedan fijadas en `NaN`.

---

## 2. El problema y cómo lo resuelve SynOP

Si durante la retropropagación o la atención aparece un único `NaN` o `Inf`, fluye directamente al optimizador y contamina para siempre los búferes `m`, `v` y todos los pesos del modelo. Por el contrario, insertar sincronizaciones host-dispositivo en cada operación para inspeccionar todos los elementos destruye el rendimiento del entrenamiento.

Las unidades aritméticas CPU/GPU que siguen IEEE-754 (el estándar internacional para representar y operar números reales en binario) no pueden impedir físicamente que se **genere** `NaN`/`Inf` ante `0 / 0` o un desbordamiento. Por ello, SynOP levanta tres fronteras para cortar su **propagación** hacia los pesos:

1. **Distinción de estados tensoriales en la frontera de entrada**: separa mediante tipos distintos los valores recién llegados desde el exterior, `FFI` o *checkpoints* respecto de los ya verificados.
2. **Solo una bandera de fallo de 4 bytes durante el paso**: sin detener la GPU en cada operación, acumula únicamente si hubo fallo y la etiqueta de la primera operación causante.
3. **Verificación de una sola pasada justo antes de actualizar pesos**: fusiona el cálculo de la norma L2 (raíz cuadrada de la suma de cuadrados de todos los gradientes) con la comprobación de finitud en un solo recorrido y, si falla, cancela el paso sin tocar los pesos.

---

## 3. Los tres estados del tensor y la bandera de fallo

Incluso para el mismo arreglo `f32`, los valores permitidos cambian según su uso. SynOP lo gestiona con tres estados distinguidos en tiempo de compilación y una bandera de 4 bytes.

:::cards
@card [Estado 1] `Unverified` (entrada sin verificar)
Tensor recién llegado desde una frontera `FFI`, un *checkpoint* en disco o un invocador externo. No puede pasarse a operaciones exclusivas de valores finitos hasta promoverlo a `Finite` o `MaskSafe` mediante una función de validación.

@card [Estado 2] `MaskSafe` (prohíbe `NaN` y `+Inf`, permite `-Inf`)
Tensor que contiene legítimamente `-Inf`, como máscaras causales o de relleno (*padding*). Bloquea `NaN` y `+Inf`; al pasar por `softmax_mask_safe`, incluso si toda una fila es `-Inf`, sanea el resultado a probabilidad `0.0` en lugar de producir `0 / 0 = NaN` y devuelve `Finite`.

@card [Estado 3] `Finite` (prohíbe `NaN`, `+Inf` y `-Inf`)
Tensor en el que se ha verificado que todos los elementos son números finitos: pesos, activaciones, pérdidas o recompensas RL. Puede pasarse sin copia adicional a operaciones que requieran `MaskSafe`.

@card [Bandera de fallo] `DeviceNumericStatus` (`4 B`)
Bandera de 4 bytes que registra el tipo de fallo (`NaN`, `+Inf`, `-Inf`) y el número de la primera operación problemática (`op_tag`) sin sincronización host-dispositivo. Se lee una sola vez en el límite del paso y se restablece a `0`.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: FFI · checkpoint · entrada externa
    Unverified --> Finite: verify_finite() (rechaza NaN, ±Inf)
    Unverified --> MaskSafe: verify_mask_safe() (rechaza NaN, +Inf)
    Finite --> MaskSafe: into_mask_safe() (coste cero)
    Finite --> Finite: add_finite() (comprueba desbordamiento)
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() (sanea filas todo -Inf a 0.0)
```

---

## 4. Diferencia frente al enfoque tradicional

:::compare
@col bad API de tensor genérica (un único tipo `f32`)
- Pesos, máscaras de atención con `-Inf` y búferes recién llegados por `FFI` comparten el mismo tipo.
- Basta omitir una comprobación de máscara o `NaN` en un solo punto para descubrir `loss=nan` miles de pasos después.
- `optimizer.step(params, grads)` acepta gradientes contaminados y corrompe permanentemente `m` y `v` en `AdamW`.
- Activar sincronización en cada operación para depurar (como `detect_anomaly(True)`) paraliza el *pipeline* de la GPU.

@col good SynOP: estados de tipo + bandera de fallo + `VerifiedGrads`
- Convierte en error de compilación pasar un tensor `Unverified` a una operación exclusiva de valores finitos.
- `softmax_mask_safe` sanea logits `MaskSafe` con filas enteras de `-Inf` a probabilidades finitas `0.0` (`Finite`).
- Durante el paso registra sin sincronización solo el tipo de fallo y la etiqueta de la primera causa en 4 bytes.
- `Optimizer::step_verified` no puede invocarse sin un token `VerifiedGrads<'a>` válido.
:::

---

## 5. Flujo real de un paso de entrenamiento

En entrenamiento de precisión mixta, `GradScaler` multiplica la pérdida por `scale` antes de retropropagar para evitar el subdesbordamiento (*underflow*, valores menores que el rango de `f16` colapsando a `0`), y vuelve a dividir por `scale` antes de actualizar. Si durante este proceso algún valor supera el límite de `f16`/`f32` y se vuelve `Inf`, hay que reducir `scale` (*backoff*) y omitir el paso.

En SynOP, `VerifiedGrads::verify`, `clip_and_verify` y `GradScaler::try_unscale_and_verify` combinan esta comprobación con el cálculo de la norma L2 en un solo recorrido. Si se detecta alguna anomalía, se cancela todo el paso antes de modificar los pesos (`params`).

```mermaid
sequenceDiagram
    autonumber
    participant Op as Kernel de cómputo / frontera FFI
    participant Flag as DeviceNumericStatus (4 B)
    participant Gate as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Op->>Flag: Al observar NaN / +Inf / -Inf, registra bits y primera etiqueta
    Note over Op,Flag: Actualiza solo la bandera sin sincronización host-dispositivo
    Gate->>Flag: check_and_clear()
    alt Bandera sucia o gradiente no finito detectado
        Flag-->>Gate: Err(NonFinite)
        Gate-->>Opt: Ok(None) — backoff de scale, pesos y (m, v) intactos
    else Todos los gradientes finitos y bandera limpia
        Gate->>Gate: Norma L2 en una pasada + finitud (+ recorte opcional)
        Gate-->>Opt: Emite Ok(VerifiedGrads&lt;'a&gt;) (préstamo inmutable impide alteración)
        Opt->>Opt: Actualiza pesos con gradientes verificados
    end
```

:::steps
#### 1. Envolver entradas externas y de `FFI` como `Unverified`
Los tensores recibidos desde *checkpoints* en disco o `FFI` se envuelven con `TypedTensor::<Unverified>::from_raw`. En este estado no compilan operaciones exclusivas de valores finitos como `add_finite`.

#### 2. Promover a `Finite` o `MaskSafe` en la frontera de ingreso
Los pesos y activaciones se comprueban con `verify_finite` y las máscaras de atención con `verify_mask_safe`. Cualquier valor rechazado marca inmediatamente los bits de fallo en `ctx.numeric_status()`.

#### 3. Sanear logits enmascarados con `softmax_mask_safe`
Los tensores tras una máscara aditiva se mantienen como `MaskSafe`. Al atravesar `softmax_mask_safe`, incluso una fila compuesta enteramente por `-Inf` se sanea a probabilidad finita `0.0` y se devuelve como `Finite`.

#### 4. Actualizar pesos solo tras emitir `VerifiedGrads<'a>`
`verify`, `clip_and_verify` o `GradScaler::try_unscale_and_verify` comprueban conjuntamente norma L2 y finitud antes de entregar el token a `step_verified`. Mientras el token exista, los gradientes quedan bloqueados contra modificaciones.
:::

---

## 6. Limitaciones y precauciones actuales

- **No impide la generación interna en unidades IEEE-754**: dentro de un kernel todavía pueden ocurrir `0 / 0` o desbordamientos; SynOP bloquea la frontera por la que los valores contaminados se **propagan hacia los pesos y el estado del optimizador**.
- **Ruta de compatibilidad `Optimizer::step()`**: además de `step_verified()`, el *trait* sigue definiendo `step()`, que acepta `&[&DenseTensor]` sin verificar.
- **Cableado interno de la bandera de 4 bytes en kernels GPU en progreso**: la disposición de bits de `DeviceNumericStatus` está diseñada para compatibilidad con `atomicOr` en GPU, pero la actualización directa desde todos los kernels GPU aún no está conectada por completo. En su lugar, la ruta para dispositivos no host de `VerifiedGrads` detecta `NaN`/`Inf` mediante `l2_norm_sq_f32` (suma de cuadrados, donde `-Inf` al elevarse al cuadrado se fusiona con `+Inf` y se informa el índice de tensor en vez del índice de elemento).
- **Alcance de la validación de entrada**: el escaneo elemento por elemento de `verify_finite` / `verify_mask_safe` opera actualmente sobre tensores accesibles desde host mediante `as_host_f32()`.
- **Advertencias en terminal y diagnóstico preventivo**: configure `SYNOP_WARN_NON_FINITE=1` para imprimir advertencias inmediatas en terminal cuando ocurra un fallo u omisión por desbordamiento. Para detectar picos excesivos de logits o colapso de entropía antes de que aparezca `NaN`, use `synop-inspect::analyze_logit_entropy`.

---

:::details Especificación de implementación (tipos Rust · disposición de bits · contratos)
| Símbolo | Disposición / firma | Garantía |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` (`0 B`) | Una aserción `const` verifica `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()`. |
| `DeviceNumericStatus` | `AtomicU32` (`4 B`) | CAS *lock-free* que preserva el primer `op_tag` y acumula bits de fallo con OR. |
| `FLAG_NAN` | bit 31 (`1u32 << 31`) | Se activa al observar `NaN`. |
| `FLAG_POS_INF` | bit 30 (`1u32 << 30`) | Se activa al observar `+Inf`. |
| `FLAG_NEG_INF` | bit 29 (`1u32 << 29`) | Se activa al observar `-Inf`. |
| `OP_TAG_MASK` | bits 0..=28 (`0x1FFF_FFFF`) | Conserva la primera etiqueta no nula de la operación causante. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | Campos privados no falsificables; el préstamo inmutable impide alterar gradientes mientras vive el token. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | Ante no finito/desbordamiento aplica *backoff* a `scale`, incrementa `skipped_steps`, limpia el *latch* y devuelve `Ok(None)`. |
| `SYNOP_WARN_NON_FINITE=1` | variable de entorno | Imprime `[SYNOP CRITICAL]` / `[SYNOP WARN]` por `stderr` solo en ramas de fallo u omisión (sobrecarga 0 en pasos normales). |
:::
