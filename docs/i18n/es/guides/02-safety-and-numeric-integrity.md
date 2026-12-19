# 02 — Arquitectura de seguridad e integridad numérica

Los frameworks de aprendizaje profundo suelen fallar **en silencio** en producción. A diferencia de los servidores web que devuelven HTTP 500 ante un error, un fallo numérico en una red neuronal produce tensores aparentemente razonables hasta que un entrenamiento de tres días colapsa en `NaN` o un worker de inferencia dentro de un motor de videojuegos provoca un fallo de segmentación en la máquina de un cliente.

SynOP trata la **eliminación de NULL, NaN, Inf y no determinismo como invariantes de primer nivel del sistema de tipos**, aplicados desde la capa escalar hoja `#![no_std]` hasta los bindings de C++20, C# y Java 23.

---

## 1. Por qué los frameworks de aprendizaje profundo fallan en silencio en producción

Antes de examinar el sistema de tipos de SynOP, considera cinco modos de fallo concretos que ocurren cada semana en frameworks tradicionales:

1. **Punteros de dispositivo NULL o de cero bytes tras OOM o vistas vacías**: Una porción de longitud cero (`shape = [0, 768]`) o una asignación fallida en GPU devuelve la dirección `0x0`. Los kernels C/CUDA posteriores la desreferencian sin comprobarla, provocando un fallo de segmentación en el controlador o comportamiento indefinido a través de FFI.
2. **Fuga de `-Inf` de la atención causal hacia gradientes o capas lineales**: Las máscaras causales triangulares superiores utilizan legítimamente `-Inf` antes de `softmax`. Si un tensor de logits enmascarado llega por accidente a una capa de proyección o a una suma residual —o si una fila completamente de relleno contiene solo valores `-Inf` (`exp(-Inf) / 0.0 = 0.0 / 0.0 = NaN`)—, `NaN` infecta silenciosamente todo el pase backward.
3. **Envenenamiento de los momentos del optimizador por `NaN`**: Un único desbordamiento en FP16 produce un gradiente `NaN`. Si `optimizer.step()` se ejecuta sin verificar la finitud, los búferes del primer y segundo momento de AdamW (`m`, `v`) quedan bloqueados permanentemente en `NaN`, destruyendo el checkpoint incluso si el siguiente lote es limpio.
4. **Deriva del RNG global mutable (`torch.manual_seed`)**: El estado global del RNG muta cada vez que *cualquier* subsistema extrae números aleatorios. Añadir una sonda de registro, reordenar workers asíncronos o fragmentar entre rangos desplaza todas las máscaras de dropout y muestras de tokens posteriores, rompiendo la reproducibilidad exacta a nivel de bit.
5. **Ordenación silenciosa ante `NaN` y aliasing in-place**: La comparación estándar de punto flotante IEEE-754 (`partial_cmp`) devuelve `None` para `NaN`, corrompiendo silenciosamente `sort_by`, `argmax` y el enrutamiento top-$k$ de expertos en MoE. Al mismo tiempo, el aliasing in-place sin verificar en grafos dinámicos sobrescribe activaciones que aún se necesitan en el pase backward.

---

## 2. El modelo de defensa de cinco capas

SynOP detiene cada uno de estos modos de fallo en la frontera más temprana posible mediante cinco capas apiladas (más determinismo transversal con PRNG con clave):

```mermaid
flowchart LR
    L1["1. Frontera de crate<br/>#![forbid(unsafe_code)]<br/>0 .unwrap() en producción"]
    L2["2. Exclusión física de NULL<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. Newtypes escalares de dominio<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. Typestate de cero bytes<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. Latch sin pasada extra<br/>DeviceNumericStatus 4B<br/>VerifiedGrads&lt;'a&gt; afín"]

    L1 --> L2 --> L3 --> L4 --> L5
```

Cada capa está diseñada para **cero penalización en tiempo de ejecución en la ruta crítica**: los marcadores fantasma ocupan `0` bytes, los escalares de dominio son valores `#[repr(transparent)]` de 4 u 8 bytes, y el latch de fallos numéricos es un único `AtomicU32` de 4 bytes que se inspecciona una sola vez por paso del optimizador.

---

## 3. Capa 1 — `#![forbid(unsafe_code)]`, fronteras auditadas, cero `.unwrap()` y `clippy.toml`

### 3.1 `#![forbid(unsafe_code)]` en la raíz del crate y mapa de fronteras `unsafe` auditadas

Doce crates centrales en Rust puro exigen `#![forbid(unsafe_code)]` en la raíz del crate:
`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework` y `synop-translate`. Además, los módulos de seguridad de cómputo dentro de `synop-compute` (`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/` y `domains/`) también imponen `#![forbid(unsafe_code)]`.

El código `unsafe` queda aislado estrictamente en fronteras de hardware, sistema operativo y ABI auditadas:

| Crate / módulo frontera | Por qué existe `unsafe` | Invariante auditado |
| :--- | :--- | :--- |
| `synop-hal::pal` | Carga dinámica de controladores `dlopen` / `dlsym`, consultas de memoria del SO | Punteros de símbolo verificados contra nulo; guardas de época de fork |
| `synop-hal::cpu` | Intrínsecos explícitos AVX2+FMA+F16C, slab Linux THP, `DenormalGuard` de MXCSR | Sondeo de ISA en tiempo de ejecución antes del despacho; slices con comprobación de límites |
| `synop-hal::accel` | APIs C de CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan y TPU PJRT | Cada puntero de dispositivo envuelto en `DeviceAddr`/`DeviceBacking` |
| `synop-ffi` | Puntos de entrada `extern "C"` para C99/C++20/C#/Java/UE5/Unity | Cada punto de entrada envuelto en `ffi_guard` (`PanicFirewall`) + `NonNull` |
| `synop-node` / `src/python` | Bindings FFI de Node-API v9 (`napi-rs`) y PyO3 | Handles verificados; pánicos de Rust convertidos en excepciones de JS/Python |
| `synop-dist` / `synop-io` / `synop-serve` | `libnccl.so.2` en tiempo de ejecución, E/S de checkpoints mmap, primitivas de pool de bajo nivel | Validación de límites + comprobaciones de cabecera mágica y alineación antes del acceso |

### 3.2 Cero `.unwrap()` en producción y prohibición global en `clippy.toml` de `partial_cmp`

Las rutas de código en producción nunca usan `.unwrap()` ni `.expect()`; devuelven errores tipados (`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`).

Además, `clippy.toml` en la raíz del repositorio prohíbe `core::cmp::PartialOrd::partial_cmp` en todo el workspace:

```toml
# clippy.toml
disallowed-methods = [
    { path = "core::cmp::PartialOrd::partial_cmp", reason = "Use FiniteF32/FiniteF64::cmp or validate finiteness + f32/f64::total_cmp to prevent silent NaN ordering corruption" },
]
```

**MAL — Rechazado por Clippy (rompe silenciosamente el enrutamiento top-$k$ si aparece `NaN`):**

```rust
// FAILS clippy (`disallowed_methods`): partial_cmp returns None on NaN,
// turning unwrap_or(Ordering::Equal) into arbitrary order corruption!
scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
```

**BIEN — Compila limpiamente con un orden total sólido:**

```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into FiniteF32, which implements Ord + Eq + Hash soundly.
let mut finite_scores: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite_scores.sort_by(|a, b| b.cmp(a));

// Option B: After validating finiteness with validate_slice_f32(&scores)?, use f32::total_cmp.
scores.sort_by(|a, b| b.total_cmp(a));
```

---

## 4. Capa 2 — Exclusión física de NULL (`synop-hal`) y `PanicFirewall` FFI (`synop-ffi`)

### 4.1 `DeviceAddr(NonZeroU64)` y `DeviceBacking::{Empty, Allocated}`

En `synop-hal::core::types`, un puntero de dispositivo nunca puede ser silenciosamente igual a `0`:

- `DeviceAddr(core::num::NonZeroU64)`: `#[repr(transparent)]`, 8 bytes. `DeviceAddr::new(0)` devuelve `None`; `checked_add(offset)` rechaza el desbordamiento cíclico de `u64`.
- `DeviceBacking`: Separa estructuralmente las vistas de cero bytes de las asignaciones activas:
  - `DeviceBacking::Empty` — tensor de cero bytes; **no contiene ningún campo de dirección**.
  - `DeviceBacking::Allocated { addr: DeviceAddr, len: NonZeroUsize }` — puntero físicamente no nulo emparejado con una longitud en bytes garantizada distinta de cero.
- `DeviceBacking::from_raw(raw_ptr, byte_len, op)` devuelve `Ok(DeviceBacking::Empty)` cuando `byte_len == 0`, `Ok(DeviceBacking::Allocated { .. })` cuando ambos son distintos de cero, y **`Err(HalError::NullPointer { op })`** si `byte_len > 0 && raw_ptr == 0`.

**MAL — Un puntero crudo + longitud permite desreferenciar NULL en un búfer no vacío:**

```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 while byte_len == 4096!
    cuda_launch_raw(raw_ptr, byte_len); // Segfault or silent driver corruption
}
```

**BIEN — Es estructuralmente imposible pasar NULL al lanzamiento de un kernel:**

```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (raw_ptr == 0, byte_len > 0) immediately with Err(HalError::NullPointer).
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;

    // Must explicitly handle Empty vs Allocated; require_allocated() returns (DeviceAddr, NonZeroUsize).
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let non_zero_ptr: u64 = addr.get(); // Type-guaranteed != 0
    let non_zero_len: usize = len.get();
    let _ = (non_zero_ptr, non_zero_len);
    Ok(())
}
```

### 4.2 `PanicFirewall` FFI y `ErrorSlot` TLS de 1032 bytes seguro ante `dlclose`

Desenrollar un pánico de Rust a través de `extern "C"` constituye Comportamiento Indefinido inmediato. Peor aún, almacenar un `String` asignado en el heap dentro de un `thread_local!` en una librería dinámica `.so`/`.dll` puede provocar un fallo crítico cuando Unity, UE5 o la JVM descargan la librería mediante `dlclose` / `FreeLibrary` mientras los destructores TLS siguen registrados.

`synop-ffi` resuelve ambos problemas en `crates/synop-ffi/src/firewall.rs`:
1. **`ffi_guard`**: Cada punto de entrada `extern "C"` se ejecuta dentro de `std::panic::catch_unwind(AssertUnwindSafe(f))`, mapeando `Ok(())` a `SYNOP_OK (0)`, los errores tipados a códigos `SynopStatus` de ancho fijo (`SYNOP_ERR_NULL_POINTER = 1`, `SYNOP_ERR_INVALID_ARG = 2`, `SYNOP_ERR_NON_FINITE = 3`, `SYNOP_ERR_OUT_OF_DOMAIN = 4`, `SYNOP_ERR_COMPUTE = 5`, `SYNOP_ERR_RL = 6`), y cualquier pánico inesperado a `SYNOP_ERR_PANIC (255)`.
2. **`ErrorSlot` TLS `Copy` (`!needs_drop`) de 1032 bytes**:
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy)]
   pub struct ErrorSlot {
       pub code: SynopStatus, // 4 bytes
       pub len: u32,          // 4 bytes
       pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
   }
   // Compile-time proof: size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
   ```
   Como `ErrorSlot` no realiza asignaciones en el heap y cumple `!needs_drop`, requiere **cero destructores TLS** y es completamente seguro frente a `dlclose`/`FreeLibrary`.
3. **API C99 de diagnóstico**: Los invocadores inspeccionan errores en el hilo actual con `synop_last_error_code()`, `synop_last_error_utf8(&out_len)` y `synop_clear_last_error()` (envueltos como `synop::last_error_code()` en C++20, `SynopSafety.LastErrorCode()` en C# y `SynopRuntime.lastErrorCode()` en Java 23).

---

## 5. Capa 3 — Newtypes escalares de dominio (`synop-dtype`)

Pasar hiperparámetros `f32` crudos propicia divisiones por cero (`eps = 0.0`), temperaturas negativas, tasas de dropout fuera de rango (`p = 1.5`) y log-probabilidades positivas corruptas (`log_p = +0.2`, lo que significa $p > 1$).

`synop-dtype::finite` define seis newtypes `#[repr(transparent)]` de sobrecarga cero validados una sola vez en la construcción mediante `try_new(...)`:

| Newtype | Tamaño | Invariante | Utilidades / constantes | Clase de fallo prevenida |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | `NaN`/`Inf` silenciosos en recompensas, pérdidas, recortes; discordancias de hash con `-0.0` |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Corrupción de pérdidas, ventajas y métricas de alta precisión |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | División por cero en `eps` de RMSNorm/Adam, `temperature` de muestreo, `max_norm` |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | Tasas de aprendizaje, decaimiento de pesos o pesos de penalización KL negativos |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | `p` de dropout, `beta1`/`beta2` de Adam, `top_p`, `lambda` de GAE inválidos |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | Log-probabilidades positivas (`p > 1`) o `-Inf` que rompen las razones de importancia de GRPO/PPO/DPO |

**MAL — `f32` crudo permite que `eps = 0.0` o log-probabilidades positivas lleguen a kernels matemáticos:**

```rust
// Nothing stops a caller from passing eps = 0.0 or log_prob = +0.5!
let bad_eps = 0.0_f32;
let bad_logp = 0.5_f32; // mathematically impossible: exp(0.5) = 1.65 > 1.0
```

**BIEN — Invariantes de dominio exigidos en la frontera con coste cero en tiempo de ejecución aguas abajo:**

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;           // rejects 0.0, -1e-5, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed still in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN

    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

Los seis tipos tienen réplicas exactas de 4B/8B en C++20 (`synop/safety.hpp`), C# (`SynOP.Safety`) y Java 23 (`rs.synop.safety.DomainScalars`).

---

## 6. Capa 4 — Typestate fantasma de cero bytes: `TypedTensor<S>` (`synop-compute`)

Una regla ingenua de «prohibir todos los infinitos en todas partes» rompe la atención estándar de los transformers, porque las máscaras causales añaden intencionadamente `-Inf` a posiciones futuras para que `exp(-Inf) == 0.0` dentro de `softmax`.

SynOP resuelve esto de forma limpia mediante un **typestate `PhantomData` sellado de 0 bytes** en `crates/synop-compute/src/typed_tensor.rs`:

```rust
#[repr(transparent)]
pub struct TypedTensor<M: NumericState = Finite> {
    inner: DenseTensor,
    _marker: PhantomData<M>,
}
// Enforced at compile time via `const _`:
// size_of::<TypedTensor<Finite>>()     == size_of::<DenseTensor>()
// size_of::<TypedTensor<MaskSafe>>()   == size_of::<DenseTensor>()
// size_of::<TypedTensor<Unverified>>() == size_of::<DenseTensor>()
```

### 6.1 Tabla exacta de transiciones de estado

| Estado origen | Operación | Estado destino | Qué demuestra / hace |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `TypedTensor<Unverified>` | Envuelve entradas FFI/disco sin validar (sin copias) |
| `TypedTensor<Unverified>` | `.verify_finite(&ctx, op)` | `TypedTensor<Finite>` | Rechaza `NaN`, `+Inf` y `-Inf` |
| `TypedTensor<Unverified>` | `.verify_mask_safe(&ctx, op)` | `TypedTensor<MaskSafe>` | Rechaza `NaN` y `+Inf`; permite `-Inf` |
| `TypedTensor<Finite>` | `.into_mask_safe()` | `TypedTensor<MaskSafe>` | Ampliación sin coste (`Finite ⊂ MaskSafe`) |
| `TypedTensor<Finite>` + `Finite` | `add_finite(&ctx, &a, &b)` | `TypedTensor<Finite>` | Rechaza desbordamientos a `±Inf` |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `TypedTensor<MaskSafe>` | Máscara triangular superior `0.0` / `-Inf` |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `TypedTensor<MaskSafe>` | Suma máscara causal/de relleno; rechaza `NaN` / `+Inf` |
| `TypedTensor<MaskSafe>` | `softmax_mask_safe(&ctx, &logits)` | `TypedTensor<Finite>` | **Purifica** `-Inf -> 0.0` (incluso filas compuestas totalmente por `-Inf` pasan a `0.0`, nunca `NaN`) |
| `TypedTensor<MaskSafe>` | `log_softmax_mask_safe(&ctx, &logits)` | `TypedTensor<MaskSafe>` | Mantiene las entradas enmascaradas `-Inf` como `-Inf`; rechaza `NaN` / `+Inf` |

### 6.2 Recorrido en Rust: MAL (error de compilación) frente a BIEN (compila limpiamente)

**MAL — NO compila (`MaskSafe` o `Unverified` no pueden colarse en `add_finite`):**

```rust
use synop_compute::{add_finite, apply_additive_mask, ComputeContext, Finite, MaskSafe, TypedTensor};

fn broken_attention(ctx: &ComputeContext) {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5]).unwrap();
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2).unwrap();
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask).unwrap();

    // COMPILE ERROR [E0308]: expected `&TypedTensor<Finite>`, found `&TypedTensor<MaskSafe>`!
    // The compiler physically blocks `-Inf` masked logits from entering a finite residual add.
    let _leaked = add_finite(ctx, &masked, &scores);
}
```

**BIEN — Purifica primero `MaskSafe -> Finite` mediante `softmax_mask_safe`:**

```rust
use synop_compute::{
    add_finite, apply_additive_mask, softmax_mask_safe, ComputeContext, ComputeResult, Finite,
    MaskSafe, TypedTensor,
};

fn safe_attention(ctx: &ComputeContext) -> ComputeResult<TypedTensor<Finite>> {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2)?;
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask)?;

    // Purifying transition: MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
    let probs: TypedTensor<Finite> = softmax_mask_safe(ctx, &masked)?;
    let residual = TypedTensor::<Finite>::zeros_f32(ctx, &[2, 2])?;

    // Compiles cleanly because `probs` is proven `Finite`!
    add_finite(ctx, &probs, &residual)
}
```

### 6.3 Recorrido en C++20 (`cpp/include/synop/tensor.hpp`, `requires` de C++20)

C++20 aplica exactamente el mismo typestate con `static_assert(sizeof(TypedTensor<State>) == sizeof(void*))` de 8 bytes y conceptos de C++20 (`requires std::is_same_v<State, ...>`):

```cpp
#include "synop/synop.hpp"

void cpp_typestate_demo() {
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) return;

    auto masked = fin.value().apply_additive_mask(mask.value()); // TypedTensor<MaskSafeState>
    if (!masked) return;

    // BAD — COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`!
    // auto bad = masked.value().add_finite(fin.value());

    // GOOD — `softmax_mask_safe()` requires `MaskSafeState` and returns `TypedTensor<FiniteState>`.
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value()); // Compiles cleanly!
        (void)combined;
    }
}
```

C# refleja exactamente esta API en tiempo de compilación mediante `TypedTensor<FiniteState>`, `TypedTensor<MaskSafeState>`, `TypedTensor<UnverifiedState>` y métodos de extensión en `TypedTensorOps` (`AddFinite`, `ApplyAdditiveMask`, `SoftmaxMaskSafe`, `LogSoftmaxMaskSafe`).

---

## 7. Capa 5 — Latch libre de bloqueos `DeviceNumericStatus` de 4 bytes y `VerifiedGrads<'a>` afín

### 7.1 Por qué los kernels separados de comprobación de NaN perjudican el ancho de banda

En un modelo de 7B–70B parámetros, lanzar un kernel separado de reducción `is_finite` después de cada operación duplica el tráfico HBM y obliga a frecuentes bloqueos de sincronización CPU–GPU. SynOP elimina ambos problemas con un **latch libre de bloqueos de 4 bytes** (`synop_compute::DeviceNumericStatus`, respaldado por un único `AtomicU32` en CPU o una bandera `atomicOr` de 4 bytes en GPU):

| Bits | Máscara | Constante | Significado |
| :--- | :--- | :--- | :--- |
| Bit 31 | `0x8000_0000` | `FLAG_NAN` | Se observó al menos un `NaN` desde la última limpieza |
| Bit 30 | `0x4000_0000` | `FLAG_POS_INF` | Se observó al menos un `+Inf` desde la última limpieza |
| Bit 29 | `0x2000_0000` | `FLAG_NEG_INF` | Se observó al menos un `-Inf` desde la última limpieza |
| Bits 0..=28 | `0x1FFF_FFFF` | `OP_TAG_MASK` | Primer `op_tag` / `OpCode` infractor (se conserva ante fallos posteriores) |

Los kernels registran fallos mediante una única escritura atómica relajada (sin sincronización host/dispositivo). En la frontera del paso del optimizador, `ctx.numeric_status().check_and_clear()` lee y limpia atómicamente los 32 bits en una sola operación.

### 7.2 `VerifiedGrads<'a>` afín de un solo uso y `Optimizer::step_verified`

En `crates/synop-autograd/src/optim.rs`, `VerifiedGrads<'a>` es un **token de capacidad afín sin `Copy` ni `Clone`** con campos privados:
- Solo puede construirse mediante `VerifiedGrads::verify(ctx, &grads)`, `VerifiedGrads::clip_and_verify(ctx, &mut grads, max_norm)` (que calcula la norma L2 global + finitud en una **única pasada fusionada de memoria**), o `GradScaler::try_unscale_and_verify(ctx, &mut grads)`.
- Debido a que toma prestado `&'a [DenseTensor]`, el borrow checker de Rust impide mutar los gradientes entre la verificación y el paso del optimizador.
- `Optimizer::step_verified(&mut self, params, grads: VerifiedGrads<'_>)` **consume `VerifiedGrads` por valor**, haciendo imposible compilar tanto actualizaciones sin verificar como pasos dobles accidentales.

**MAL — NO compila (no se puede falsificar el token ni ejecutar un doble paso):**

```rust
// 1. COMPILE ERROR: private fields prevent constructing VerifiedGrads directly!
// let forged = VerifiedGrads { grads: &grads, total_norm: FiniteF32::ONE };

// 2. COMPILE ERROR [E0382]: use of moved value `verified` (prevents accidental double-step)!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // <-- rejected by Rust borrow checker!
```

**BIEN — Paso AMP transaccional + recuperación limpia ante NaN con `GradScaler` y `synop-inspect`:**

```rust
use synop_autograd::{GradScaler, Optimizer};
use synop_compute::{ComputeContext, ComputeResult, DenseTensor};
use synop_inspect::NormChecker;

fn train_step_amp<O: Optimizer>(
    ctx: &ComputeContext,
    scaler: &mut GradScaler,
    opt: &mut O,
    params: &mut [&mut DenseTensor],
    grads: &mut [DenseTensor],
    step: usize,
) -> ComputeResult<bool> {
    // Unscales by 1/scale, checks DeviceNumericStatus + gradient finiteness.
    // On NaN/Inf: backs off `scaler.scale`, clears latch, increments `skipped_steps`, returns Ok(None).
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            // Consumes the affine VerifiedGrads token; weights only mutate when 100% proven finite.
            opt.step_verified(params, verified)?;
            Ok(true)
        }
        None => {
            // Clean recovery: weights and optimizer moments were NEVER touched.
            let checker = NormChecker::default();
            for (idx, g) in grads.iter().enumerate() {
                if let Ok(slice) = g.as_host_f32() {
                    let m = checker.compute_tensor_norms(slice, None);
                    if m.nan_count > 0 || m.pos_inf_count > 0 || m.neg_inf_count > 0 {
                        eprintln!(
                            "[step {step}] skipped update: grad[{idx}] had {} NaN, {} +Inf, {} -Inf; new loss scale={}",
                            m.nan_count, m.pos_inf_count, m.neg_inf_count, scaler.scale
                        );
                    }
                }
            }
            Ok(false)
        }
    }
}
```
(Para handles `synop_tensor::Tensor` de Capa 2, `synop_inspect::scan_non_finite(ctx, &tensor)` también proporciona un escaneo directo de solo lectura `(nan_count, inf_count)`.)

---

## 8. PRNG determinista con clave (`PhiloxRng` + `RngDomain`)

Un RNG global mutable (`torch.manual_seed`) acopla subsistemas independientes entre sí: cambiar una tasa de dropout o registrar una sonda aleatoria altera silenciosamente la inicialización de pesos y el barajado de datos aguas abajo.

`synop-dtype::rng` implementa **Philox-4x32-10** basado en contadores (`Philox4x32`, `PhiloxKey`, `PhiloxRng`) con cuatro garantías matemáticas:
1. **Separación explícita mediante `RngDomain`**: Etiquetas distintas de 64 bits combinadas mediante mezcla Philox de 10 rondas (`PhiloxKey::from_seed_domain`) garantizan cero colisiones de flujo de clave entre subsistemas incluso usando la misma semilla de usuario:
   `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG` y `TELEMETRY`.
2. **Bifurcación criptográfica de hijos (`fork`)**: `rng.fork(rank_id)` o `rng.fork(layer_idx)` deriva flujos no correlacionados de manera determinista a través de cualquier número de GPUs o hilos.
3. **Cero sesgo de módulo**: `next_bounded_u32` / `next_bounded_u64` y `shuffle` emplean el método exacto de rechazo por multiplicación alta de Lemire.
4. **Sin fallos de `ln(0)` y precisión completa de 53 bits**: `next_open01_f64()` mapea estrictamente a `(0.0, 1.0)` (seguro para gaussianas Box-Muller y Gumbel-Max `-ln(-ln(u))`), evitando sesgos de cuantización categórica de 24 bits en vocabularios grandes.

```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer child stream: unaffected by how many draws happen in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Fisher-Yates shuffle
let _ = (u, indices);
```

Cuando `synop-translate` ingiere un modelo PyTorch que contiene llamadas con estado `torch.randn(...)`, tanto `DialectVerifier` (modo canónico) como `SourceRewriter` (modo de reescritura híbrido) elevan automáticamente dichas llamadas a flujos explícitos con clave `PhiloxRng` / `jax.random.split`.

---

## 9. Hoja de referencia rápida de invariantes de seguridad

| Capa | Mecanismo | Cumplimiento | Sobrecarga en ruta crítica | Crate principal |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, cero `.unwrap()`, prohibición de `partial_cmp` en `clippy.toml` | Tiempo de compilación | `0` | Los 12 crates centrales en Rust puro |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | Tiempo de compilación + frontera | `0` bytes extra (nicho `NonZero`) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + `ErrorSlot` TLS `Copy` de 1032B | Frontera en tiempo de ejecución | 1 limpieza de celda TLS por llamada FFI | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | Construcción + tiempo de compilación | `0` (`#[repr(transparent)]`, 4B/8B) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified \| Finite \| MaskSafe>` (`PhantomData`) | Tiempo de compilación + ingreso | `0` bytes (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | `DeviceNumericStatus` 4B + `VerifiedGrads<'a>` afín + `step_verified` | Pasada fusionada única + compilación | `0` pasadas de memoria extra | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + rechazo de Lemire | Construcción + clave explícita | Caché de bloque de 4 palabras (4× menos rondas) | `synop-dtype` |

---

## 10. Preguntas frecuentes y solución de problemas

- **¿Añade `TypedTensor<S>` sobrecarga de memoria o tiempo de ejecución?**
  No. `TypedTensor<S>` es `#[repr(transparent)]` con un marcador `PhantomData<S>` de 0 bytes (las aserciones `const _` demuestran un tamaño idéntico a `DenseTensor` en Rust, y `static_assert(sizeof == sizeof(void*))` demuestra 8 bytes en C++20). La validación solo se ejecuta en fronteras de ingreso externo o cambios de estado.
- **¿Por qué `softmax_mask_safe` tiene éxito en una fila compuesta totalmente por `-Inf` en lugar de devolver `NaN`?**
  En lotes con relleno de longitud variable, una fila de consulta completamente rellenada puede tener todas sus claves enmascaradas a `-Inf`. El `exp(x - max)` estándar calcula `exp(-Inf - (-Inf)) = exp(NaN) = NaN`. `softmax_mask_safe` mapea explícitamente las filas completamente de `-Inf` a probabilidades exactas de `0.0` para que el invariante `TypedTensor<Finite>` devuelto siempre se mantenga.
- **Clippy rechazó mi llamada a `.partial_cmp()` — ¿qué debo escribir en su lugar?**
  Valida primero la finitud (`FiniteF32::try_new` o `validate_slice_f32`), y luego utiliza `FiniteF32::cmp` o `f32::total_cmp` / `f64::total_cmp`.
- **¿Cómo diagnostico `SYNOP_ERR_NON_FINITE` (código `3`) desde C++20, C# o Java?**
  Inspecciona el mensaje de diagnóstico local del hilo (`err.message` en `synop::Expected` / `SynopResult` / `synop_last_error_utf8`) y consulta `numeric_status_snapshot()` (`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`) antes de limpiar con `numeric_status_clear()`.
- **¿Cuándo debo usar `VerifiedGrads::clip_and_verify` frente a `GradScaler::try_unscale_and_verify`?**
  Usa `VerifiedGrads::clip_and_verify` en entrenamiento FP32/BF16 cuando desees recorte de gradiente L2 fusionado + verificación de finitud en una sola pasada. Usa `GradScaler::try_unscale_and_verify` en entrenamiento FP16 AMP para que el desescalado dinámico de la pérdida, la detección de desbordamiento, el retroceso automático y el salto de paso ocurran atómicamente antes de tomar prestado `&mut params`.
