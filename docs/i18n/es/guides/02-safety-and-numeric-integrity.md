# 02 — Arquitectura de seguridad e integridad numérica

Los frameworks de aprendizaje profundo sufren con frecuencia errores silenciosos en producción: punteros de dispositivo nulos tras un OOM o asignaciones de tamaño cero, propagación silenciosa de `NaN`/`Inf` a través de máscaras de atención causal o pasadas hacia atrás de precisión mixta, y mutación no determinista del estado global de RNG.

SynOP trata **la eliminación de NULL, NaN e Inf como un invariante de primer nivel del sistema de tipos**, no como una comprobación añadida a posteriori.

---

## 1. El modelo de defensa en cinco capas

```mermaid
flowchart LR
    L1["1. Frontera de crate<br/>#![forbid(unsafe_code)]<br/>0 .unwrap() en producción"]
    L2["2. Exclusión física de NULL<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. Newtypes escalares de dominio<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. Typestate de cero bytes<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. Latch sin pasada extra<br/>DeviceNumericStatus de 4B<br/>VerifiedGrads&lt;'a&gt; afín"]

    L1 --> L2 --> L3 --> L4 --> L5
```

---

## 2. Contención de `unsafe` por crate y cero `.unwrap()`

- **Crates de núcleo en Rust puro** (`synop-dtype`, `synop-opschema`, `synop-dist`, `synop-graph`, `synop-tensor`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-serve`, `synop-framework`, `synop-translate`) exigen `#![forbid(unsafe_code)]` en la raíz del crate.
- **Aislamiento de `unsafe`**: el código `unsafe` existe estrictamente dentro de los módulos de frontera con el sistema operativo y el hardware (`synop-hal::pal`, cargadores dinámicos de controladores de dispositivo y puntos de entrada ABI de FFI en `synop-ffi` / `synop-node`), auditado frente a invariantes explícitos.
- **Cero `.unwrap()` en producción**: el código de producción devuelve errores tipados (`ComputeError`, `HalError`, `InspectError`, `TranslateError`, etc.) en lugar de provocar un pánico.
- **Prohibición de ordenamiento inseguro ante NaN**: `clippy.toml` prohíbe `partial_cmp` en favor del orden total (`f32::total_cmp` / `f64::total_cmp`), de modo que un `NaN` nunca corrompa silenciosamente ordenaciones, `argmax` ni enrutamiento top-$k$.

---

## 3. Exclusión física de NULL (`synop-hal`)

Los tensores de cero bytes y los búferes no asignados son una fuente habitual de desreferencias de punteros nulos entre controladores de GPU y fronteras FFI de C.

SynOP separa estructuralmente el almacenamiento de respaldo en `synop-hal`:

- `DeviceAddr(NonZeroU64)`: un puntero de dispositivo asignado es garantizadamente distinto de cero a nivel de tipo. Construir `DeviceAddr::new(0)` devuelve `Err(HalError::NullPointer)`.
- `DeviceBacking`:
  - `DeviceBacking::Empty` — vista o tensor de tamaño cero; no puede desreferenciarse como dirección de dispositivo.
  - `DeviceBacking::Allocated { addr: DeviceAddr, bytes: usize, ... }` — asignación físicamente no nula.
- A través de FFI en C99/C++20/C#/Java (`synop-ffi`), cada identificador opaco atraviesa un cortafuegos de comprobación de nulos y un `PanicFirewall` por hilo (`catch_unwind` + código de error + `synop_last_error_message()`), garantizando que los pánicos de Rust nunca se desenrollen cruzando fronteras ABI.

---

## 4. Newtypes numéricos de dominio (`synop-dtype`)

Los hiperparámetros, probabilidades, pesos de pérdida y tasas de aprendizaje se validan una sola vez en el momento de su construcción mediante newtypes sin sobrecoste:

| Tipo | Invariante | Uso típico |
| :--- | :--- | :--- |
| `FiniteF32` / `FiniteF64` | `v.is_finite()` (rechaza `NaN`, `+Inf`, `-Inf`) | Pérdidas, recompensas, recortes de gradiente, temperaturas |
| `PositiveF32` / `PositiveF64` | `v.is_finite() && v > 0.0` | `eps`, tasas de aprendizaje, cotas inferiores de varianza, `theta` de RoPE |
| `NonNegativeF32` | `v.is_finite() && v >= 0.0` | Decaimiento de pesos, normas L1/L2, penalizaciones KL |
| `UnitIntervalF32` | `0.0 <= v <= 1.0` | Tasas de dropout, decaimiento EMA, $\epsilon$ de recorte en PPO |
| `LogProbF32` | `v.is_finite() && v <= 0.0` | Log-probabilidades de tokens en RLVR (`GRPO`, `PPO`, `DPO`) |

---

## 5. Typestate fantasma de cero bytes: `TypedTensor<S>` (`synop-compute`)

Las máscaras de atención causal contienen legítimamente $-\infty$ (`-inf`) antes de aplicar `softmax`. Tratar todos los tensores como idénticamente «finitos» obligaría a prohibir el enmascaramiento causal estándar o a desactivar por completo la comprobación de NaN/Inf.

SynOP resuelve esto mediante un **typestate `PhantomData` de cero bytes** (`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()`):

- `TypedTensor<Unverified>`: tensor recién cargado o importado externamente; debe verificarse antes de entrar en pipelines matemáticos seguros.
- `TypedTensor<Finite>`: demostrado libre de `NaN` y `±Inf`.
- `TypedTensor<MaskSafe>`: demostrado libre de `NaN` y `+Inf`, permitiendo `-Inf` exclusivamente para máscaras de atención aditivas.

### Transiciones de estado (exigidas en tiempo de compilación)

```
DenseTensor / Unverified
   ├── verify_finite() ──────────▶ TypedTensor<Finite>
   └── causal_mask_f32() ────────▶ TypedTensor<MaskSafe>

TypedTensor<Finite> + TypedTensor<MaskSafe>
   └── apply_additive_mask() ────▶ TypedTensor<MaskSafe>
           └── softmax_mask_safe() ──▶ TypedTensor<Finite>   (purifies -inf -> 0.0!)
```

Este mismo typestate se preserva no solo en Rust (`synop_compute::TypedTensor<S>`), sino también en **C++20** (`synop::TypedTensor<synop::FiniteState>` / `MaskSafeState` / `UnverifiedState`, sin sobrecoste en tiempo de ejecución) y en **C#** (`TypedTensor<FiniteState>`).

---

## 6. Latch numérico sin pasada extra y token afín `VerifiedGrads<'a>`

Comprobar cada tensor de gradiente en un kernel separado desperdicia ancho de banda de memoria en modelos grandes. SynOP emplea un diseño en dos partes sin pasada adicional:

1. **Latch libre de bloqueos `DeviceNumericStatus` de 4 bytes**: los kernels de cómputo y las pasadas hacia atrás activan de forma atómica banderas de bits (`HAS_NAN`, `HAS_INF`, `HAS_SUBNORMAL`) mientras escriben las salidas en la misma pasada de memoria.
2. **Token afín `VerifiedGrads<'a>`**:
   - `verify_grads(...)` inspecciona el latch y los búferes de gradientes, y produce un token de capacidad de un solo uso `VerifiedGrads<'a>` únicamente cuando todos los gradientes son finitos.
   - `Optimizer::step_verified(&mut self, verified: VerifiedGrads<'_>)` **consume** el token por valor, garantizando en tiempo de compilación que un paso del optimizador no pueda aplicar gradientes corruptos con `NaN`/`Inf` a los parámetros del modelo.

---

## 7. PRNG determinista con clave (`PhiloxRng`)

El estado global mutable del generador aleatorio rompe la reproducibilidad en ejecuciones multi-GPU, multihilo y entre frameworks.

- `synop-dtype::PhiloxRng` implementa **Philox-4x32-10** basado en contadores con separación explícita de dominios (`RngDomain::WEIGHT_INIT`, `RngDomain::DROPOUT`, `RngDomain::SAMPLING`, `RngDomain::EXPLORATION`).
- Cuando `synop-translate` ingiere un modelo PyTorch que utiliza `torch.randn(...)` con estado implícito, tanto `DialectVerifier` (modo canónico) como `SourceRewriter` (modo de reescritura híbrida) lo elevan automáticamente a flujos explícitos con clave `PhiloxRng` / `jax.random.split`.
