# ¿Qué son los typestates en tiempo de compilación y la seguridad numérica?

:::tldr
- **Objetivo** | Comprender cómo los typestates de Rust de cero bytes, un latch atómico de 4 bytes y los tokens afines de gradiente bloquean la corrupción silenciosa por `NaN`/`Inf`.
- **Estados** | `Unverified` -> `MaskSafe` (`-Inf` permitido) -> `Finite` (sin `NaN`, sin `±Inf`) -> `VerifiedGrads<'a>`
- **Costo** | `0 B` de sobrecarga de memoria en ejecución para `PhantomData<M>`; un único latch `AtomicU32` sin bloqueos entre límites de paso.
:::

---

## 1. ¿Qué es un typestate en Rust?

Un **typestate** codifica la invariante en tiempo de ejecución de un valor directamente en su parámetro de tipo en tiempo de compilación. En `synop-compute`, `TypedTensor<M>` envuelve `DenseTensor` junto con `PhantomData<M>` mediante `#[repr(transparent)]`.

Una aserción `const` en tiempo de compilación demuestra `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()` para los tres estados. El sistema de tipos rechaza llamadas inválidas al compilar sin asignar un solo byte adicional.

:::cards
@card [STATE] `Unverified` (Entrada)
Envuelve tensores crudos provenientes de FFI, checkpoints en disco o llamadores externos mediante `TypedTensor::from_raw`. No puede entrar en kernels exclusivos para valores finitos hasta ser promovido.

@card [STATE] `MaskSafe` (Sin `NaN` / `+Inf`)
Rechaza `NaN` y `+Inf`, permitiendo `-Inf` para máscaras de atención causales y de relleno (*padding*). Se construye directamente con `causal_mask_f32` o `verify_mask_safe`.

@card [STATE] `Finite` (Estrictamente finito)
Comprobado libre de `NaN`, `+Inf` y `-Inf` para pesos, activaciones, pérdidas y tensores de RL. Se amplía a `MaskSafe` sin costo mediante `into_mask_safe`.

@card [LATCH] `DeviceNumericStatus` (`4 B`)
Un único `AtomicU32` que registra `FLAG_NAN` (bit 31), `FLAG_POS_INF` (bit 30), `FLAG_NEG_INF` (bit 29) y el primer `op_tag` (bits 0..=28). Evita detenciones host/dispositivo por cada kernel.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: from_raw(DenseTensor)
    Unverified --> Finite: verify_finite() [rechaza NaN, +Inf, -Inf]
    Unverified --> MaskSafe: verify_mask_safe() [rechaza NaN, +Inf]
    Finite --> MaskSafe: into_mask_safe() [ampliación sin costo]
    Finite --> Finite: add_finite() [desbordamiento comprobado]
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() [purifica filas -Inf]
```

---

## 2. Por qué `f32` y `void*` sin tipo causan corrupción silenciosa en ML

En las APIs tensoriales estándar, una máscara causal con `-Inf`, un tensor de pesos válido y un gradiente corrupto con `NaN` comparten el mismo tipo en ejecución. Una sola comprobación omitida propaga `NaN` hacia los búferes de momento del optimizador y arruina horas de entrenamiento.

Comprobar cada tensor con una sincronización bloqueante del host tras cada operación destruye el rendimiento. SynOP separa los contratos de tiempo de compilación de la verificación en ejecución para que las comprobaciones ocurran solo en las fronteras de confianza y al confirmar cada paso.

:::compare
@col bad APIs tensoriales con `f32` crudo / sin tipo
- Pesos, máscaras con `-Inf` y búferes FFI sin validar comparten un único tipo.
- Omitir una verificación de máscara o `NaN` falla en silencio hasta que la pérdida imprime `nan` miles de pasos después.
- `step(params, grads)` del optimizador acepta gradientes envenenados sin resistencia del compilador.
- Llamar a `cudaDeviceSynchronize()` por operación para inspeccionar valores detiene los pipelines de la GPU.

@col good Typestates de SynOP + `DeviceNumericStatus` + `VerifiedGrads`
- El trait sellado `NumericState` impide en tiempo de compilación que tensores `Unverified` entren en `add_finite`.
- `softmax_mask_safe` consume `MaskSafe` (incluidas filas compuestas solo por `-Inf`) y emite probabilidades `Finite` probadas.
- Los kernels críticos registran fallos en un latch `AtomicU32` de 4 bytes sin bloquear el pipeline.
- `Optimizer::step_verified` exige un token `VerifiedGrads<'a>` de campos privados que no puede falsificarse.
:::

---

## 3. Flujo de seguridad numérica de extremo a extremo

El latch `DeviceNumericStatus` de 4 bytes coopera con `VerifiedGrads<'a>` y `GradScaler::try_unscale_and_verify` en cada paso del optimizador. Como `VerifiedGrads<'a>` sostiene `&'a [DenseTensor]`, el comprobador de préstamos (*borrow checker*) de Rust impide mutar los gradientes mientras el token está vivo.

```mermaid
sequenceDiagram
    autonumber
    participant Kernel as Kernel de cómputo / FFI
    participant Latch as DeviceNumericStatus (4B AtomicU32)
    participant Scaler as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Kernel->>Latch: record(op_tag, kind) en NaN / +Inf / -Inf
    Note over Kernel,Latch: CAS sin bloqueos conserva el primer op_tag y aplica OR a los bits de fallo
    Scaler->>Latch: check_and_clear()
    alt Latch sucio o gradiente no finito detectado
        Latch-->>Scaler: Err(NonFinite)
        Scaler-->>Opt: Ok(None) — escala reducida, parámetros intactos
    else Todos los gradientes finitos y latch limpio
        Scaler->>Scaler: Norma L2 + comprobación de finitud fusionada en una pasada (+ recorte opcional)
        Scaler-->>Opt: Ok(VerifiedGrads&lt;'a&gt;) [campos privados]
        Opt->>Opt: Muta pesos de forma segura usando gradientes verificados
    end
```

:::steps
#### 1. Etiquetar entradas externas como `Unverified`
Envuelve tensores no confiables provenientes de FFI, disco o búferes de usuario en `TypedTensor::<Unverified>::from_raw`. Las llamadas directas a `add_finite` o `apply_additive_mask` no compilan.

#### 2. Promover en la frontera de entrada
Llama a `verify_finite` para pesos y activaciones, o a `verify_mask_safe` cuando se esperan máscaras `-Inf`. Cualquier valor rechazado registra el bit de fallo dentro de `ctx.numeric_status()`.

#### 3. Purificar logits enmascarados mediante `softmax_mask_safe`
`apply_additive_mask` produce `TypedTensor<MaskSafe>`, y `log_softmax_mask_safe` preserva `MaskSafe`. Pasar logits enmascarados a `softmax_mask_safe` convierte filas completamente enmascaradas con `-Inf` en probabilidades finitas `0.0` y devuelve `TypedTensor<Finite>`.

#### 4. Confirmar pesos únicamente con `VerifiedGrads<'a>`
Llama a `VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify` o `GradScaler::try_unscale_and_verify`. Cada función lee los gradientes en una sola pasada fusionada para norma L2 y finitud, limpia `DeviceNumericStatus` y entrega el token afín a `Optimizer::step_verified`.
:::

---

## 4. Referencia de disposición de bits y contratos

:::details Disposición de bits de `DeviceNumericStatus` y pruebas de typestate
| Símbolo | Disposición / Firma | Garantía |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` | `0 B` de sobrecarga; igualdad `size_of` en compilación con `DenseTensor`. |
| `FLAG_NAN` | Bit 31 (`1u32 << 31`) | Se activa cuando cualquier kernel observa `NaN`. |
| `FLAG_POS_INF` | Bit 30 (`1u32 << 30`) | Se activa cuando cualquier kernel observa `+Inf`. |
| `FLAG_NEG_INF` | Bit 29 (`1u32 << 29`) | Se activa cuando cualquier kernel observa `-Inf`. |
| `OP_TAG_MASK` | Bits 0..=28 (`0x1FFF_FFFF`) | Conserva el primer `op_tag` infractor distinto de cero ante escrituras concurrentes. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | Sus campos privados impiden falsificaciones; el préstamo inmutable bloquea mutaciones concurrentes del gradiente. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | Ante desbordamiento, reduce `scale`, incrementa `skipped_steps`, limpia el latch y devuelve `Ok(None)`. |
:::
