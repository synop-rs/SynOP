# 02 — Arquitectura de seguridad e integridad numérica

:::tldr
- **Objetivo** | Eliminar punteros NULL de dispositivo, propagación silenciosa de NaN/Inf, momentos de optimizador corruptos y deriva global del RNG en los 6 lenguajes.
- **Orden** | Pipeline de 5 capas -> Typestate y secuencia de paso -> Comparaciones inseguro vs SynOP -> PanicFirewall FFI y PhiloxRng -> Referencia técnica.
- **Garantía** | Sobrecarga cero en la ruta crítica: typestates fantasma de `0` bytes, escalares `#[repr(transparent)]` de 4B/8B y un único latch de fallo `AtomicU32` de 4B.
:::

---

## 1. El pipeline de defensa en 5 capas

SynOP detiene fallos numéricos y de memoria en la primera barrera de compilación o de frontera mediante cinco capas apiladas y determinismo PRNG con clave.

```mermaid
flowchart TD
    L1["1. Frontera de crate<br/>#![forbid(unsafe_code)] · clippy.toml"]:::copper
    L2["2. NULL físico y FFI<br/>DeviceBacking · PanicFirewall 1032B"]:::teal
    L3["3. Newtypes escalares de dominio<br/>FiniteF32 · PositiveF32 · LogProbF32"]:::teal
    L4["4. Typestate de cero bytes<br/>TypedTensor&lt;Unverified · MaskSafe · Finite&gt;"]:::teal
    L5["5. Latch de fallo y token afín<br/>DeviceNumericStatus 4B · VerifiedGrads&lt;'a&gt;"]:::copper

    L1 --> L2 --> L3 --> L4 --> L5
```

| Modo de fallo en producción | Causa raíz en frameworks tradicionales | Capa de defensa en SynOP | Crate(s) principal(es) |
| :--- | :--- | :--- | :--- |
| **Desreferencia NULL / 0 bytes en dispositivo** | OOM o vista vacía (`[0, 768]`) pasa `0x0` a kernels C/CUDA | **L2**: `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | `synop-hal` |
| **Fuga de `-Inf` causal / NaN por fila toda `-Inf`** | Logits enmascarados entran en capas lineales o `exp(-Inf)/0 = NaN` | **L4**: `TypedTensor<MaskSafe>` purificado vía `softmax_mask_safe` -> `Finite` | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **Momentos del optimizador envenenados con NaN** | Un `optimizer.step()` sin validar fija `(m, v)` de AdamW en `NaN` | **L5**: `DeviceNumericStatus` de 4B + `VerifiedGrads<'a>` afín + `GradScaler` | `synop-compute`, `synop-autograd` |
| **Deriva del RNG global mutable** | `torch.manual_seed` acopla dropout, logging y particionado por rango | **PRNG**: `PhiloxRng` + 13 etiquetas `RngDomain` + `fork()` criptográfico | `synop-dtype`, `synop-translate` |
| **Ordenación silenciosa con NaN y pánicos `.unwrap()`** | `partial_cmp` devuelve `None` ante `NaN`, corrompiendo el enrutado top-$k$ | **L1**: `#![forbid(unsafe_code)]`, cero `.unwrap()`, veto a `partial_cmp` en `clippy.toml` | 12 crates núcleo + `clippy.toml` |

---

## 2. Typestate en compilación y orden de ejecución

### Transiciones de typestate (`TypedTensor<S>`)

`TypedTensor<S>` (`crates/synop-compute/src/typed_tensor.rs`) es `#[repr(transparent)]` sobre `DenseTensor` con un marcador `PhantomData<S>` de `0` bytes (`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()` en Rust; `8` bytes en C++20).

```mermaid
stateDiagram-v2
    direction LR
    state "TypedTensor&lt;Unverified&gt;<br/>Entrada FFI / disco sin validar" as Unverified
    state "TypedTensor&lt;MaskSafe&gt;<br/>Permite -Inf; sin NaN/+Inf" as MaskSafe
    state "NonFiniteError<br/>NaN o Inf rechazado" as NonFiniteError
    state "TypedTensor&lt;Finite&gt;<br/>Valores 100% finitos" as Finite

    [*] --> Unverified : from_raw()
    Unverified --> MaskSafe : verify_mask_safe()
    Unverified --> NonFiniteError : NaN / Inf
    Unverified --> Finite : verify_finite()
    MaskSafe --> Finite : softmax_mask_safe()
```

### Orden de ejecución de un paso de entrenamiento

Los kernels registran fallos numéricos con una sola escritura atómica relajada de 4 bytes (`DeviceNumericStatus`), sin sincronizar con el host en cada operador. `VerifiedGrads<'a>` lee y limpia el latch una sola vez en la frontera del optimizador antes de mutar los pesos.

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host
    participant Kern as Autograd / Kernel
    participant Latch as DeviceNumericStatus (4B)
    participant Grads as VerifiedGrads&lt;'a&gt;
    participant Opt as Optimizador

    Host->>Kern: pasada forward &amp; backward
    Kern->>Latch: atomicOr(flags | op_tag) ante NaN/Inf
    Host->>Grads: clip_and_verify() / try_unscale_and_verify()
    Grads->>Latch: check_and_clear() (intercambio atómico)
    Latch-->>Grads: limpio (0) o máscara de fallo + primer op_tag
    Note over Grads,Opt: Si hay fallo: GradScaler reduce escala, limpia latch y devuelve None (pesos intactos)
    Grads->>Opt: step_verified(params, verified) [consume token]
    Opt-->>Host: pesos actualizados con gradientes probadamente finitos
```

### Ciclo de vida de seguridad en cinco pasos

:::steps
#### 1. Aplicar fronteras de crate y ordenación total

Doce crates en Rust puro (`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework`, `synop-translate`) y los módulos de seguridad de `synop-compute` (`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/`, `domains/`) imponen `#![forbid(unsafe_code)]`. El código de producción devuelve errores tipados (`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`) sin `.unwrap()`, y `clippy.toml` prohíbe `core::cmp::PartialOrd::partial_cmp`.

#### 2. Envolver memoria de dispositivo en `DeviceBacking`

`synop-hal::core::types` define `DeviceAddr(NonZeroU64)` de 8 bytes (con `checked_add` protegido contra desbordamiento) y `DeviceBacking::{Empty, Allocated { addr: DeviceAddr, len: NonZeroUsize }}`. `DeviceBacking::from_raw(raw_ptr, byte_len, op)` separa vistas vacías (`byte_len == 0`) de asignaciones activas y rechaza `byte_len > 0 && raw_ptr == 0` con `Err(HalError::NullPointer { op })`.

#### 3. Validar hiperparámetros en escalares de dominio

Construya escalares `#[repr(transparent)]` una sola vez en la frontera de la API con `try_new(...)`; C++20 (`synop/safety.hpp`), C# (`SynOP.Safety`) y Java 23 (`rs.synop.safety.DomainScalars`) exponen layouts idénticos de 4B/8B.

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;            // rejects <= 0.0, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN
    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

#### 4. Propagar transiciones de estado en `TypedTensor<S>`

Cada transición se verifica en tiempo de compilación en Rust, C++20 (`requires std::is_same_v<State, ...>`) y C# (métodos de extensión `TypedTensorOps`).

| Estado origen | Operación | Estado destino | Garantía |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `Unverified` | Envoltorio de entrada sin copia |
| `Unverified` | `.verify_finite(&ctx, op)` | `Finite` | Rechaza `NaN`, `+Inf`, `-Inf` |
| `Unverified` | `.verify_mask_safe(&ctx, op)` | `MaskSafe` | Rechaza `NaN`, `+Inf`; permite `-Inf` |
| `Finite` | `.into_mask_safe()` | `MaskSafe` | Ampliación sin coste (`Finite ⊂ MaskSafe`) |
| `Finite` + `Finite` | `add_finite(&ctx, &a, &b)` | `Finite` | Rechaza desbordamiento a `±Inf` |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `MaskSafe` | Máscara triangular superior `0.0` / `-Inf` |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `MaskSafe` | Rechaza `NaN` / `+Inf` |
| `MaskSafe` | `softmax_mask_safe(&ctx, &logits)` | `Finite` | Purifica `-Inf -> 0.0` (filas todo `-Inf` -> `0.0`, nunca `NaN`) |
| `MaskSafe` | `log_softmax_mask_safe(&ctx, &logits)` | `MaskSafe` | Preserva `-Inf`; rechaza `NaN` / `+Inf` |

#### 5. Confirmar actualizaciones con `DeviceNumericStatus` y `VerifiedGrads<'a>`

`DeviceNumericStatus` empaqueta banderas de fallo en un `AtomicU32` de 4 bytes (o `atomicOr` en GPU): Bit 31 (`0x8000_0000`, `FLAG_NAN`), Bit 30 (`0x4000_0000`, `FLAG_POS_INF`), Bit 29 (`0x2000_0000`, `FLAG_NEG_INF`) y Bits 0..=28 (`0x1FFF_FFFF`, `OP_TAG_MASK` con el primer `OpCode` infractor). Construya el token afín (ni `Copy` ni `Clone`) mediante `VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify` (una sola pasada fusionada de norma L2 + finitud) o `GradScaler::try_unscale_and_verify` (AMP).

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
    // Unscales by 1/scale and checks DeviceNumericStatus + gradient finiteness.
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            opt.step_verified(params, verified)?; // Consumes affine token; weights mutate only when finite
            Ok(true)
        }
        None => {
            // Weights and optimizer moments were never touched; diagnose offending tensors.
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

Para handles `synop_tensor::Tensor` de Capa 2, `synop_inspect::scan_non_finite(ctx, &tensor)` ofrece un escaneo directo de solo lectura `(nan_count, inf_count)`.
:::

---

## 3. Patrones inseguros frente a garantías de SynOP

### 1. Ordenación y veto de `partial_cmp` en `clippy.toml`

:::compare
@col bad `partial_cmp` silencioso con NaN (bloqueado por Clippy)
```rust
// FAILS clippy (`disallowed_methods`):
// partial_cmp returns None on NaN, turning
// unwrap_or(Ordering::Equal) into top-k corruption.
scores.sort_by(|a, b| {
    b.partial_cmp(a)
        .unwrap_or(std::cmp::Ordering::Equal)
});
```

@col good Orden total mediante `FiniteF32` o `total_cmp`
```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into Ord + Eq + Hash FiniteF32.
let mut finite: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite.sort_by(|a, b| b.cmp(a));

// Option B: After validate_slice_f32(&scores)?, sort totally.
scores.sort_by(|a, b| b.total_cmp(a));
```
:::

### 2. Punteros crudos de dispositivo frente a `DeviceBacking`

:::compare
@col bad Puntero `u64` + longitud sin comprobar
```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 with byte_len == 4096.
    // Dereferences NULL inside GPU/C kernel.
    cuda_launch_raw(raw_ptr, byte_len);
}
```

@col good `DeviceBacking::from_raw` + `NonZeroU64`
```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (0, >0) immediately with HalError::NullPointer.
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let (_non_zero_ptr, _non_zero_len) = (addr.get(), len.get());
    Ok(())
}
```
:::

### 3. Actualizaciones sin validar y fugas de máscara frente a typestate + token afín

:::compare
@col bad Fuga de `MaskSafe` o doble paso del optimizador
```rust
// 1. COMPILE ERROR [E0308]: MaskSafe cannot enter add_finite!
let masked = apply_additive_mask(&ctx, &scores, &mask)?;
let _leaked = add_finite(&ctx, &masked, &scores);

// 2. COMPILE ERROR: private fields block forging VerifiedGrads;
//    [E0382] blocks double-stepping after move!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // rejected!
```

@col good Purificación `softmax_mask_safe` + `step_verified` de un solo uso
```rust
// 1. Purify MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
let masked: TypedTensor<MaskSafe> = apply_additive_mask(&ctx, &scores, &mask)?;
let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;
let residual = TypedTensor::<Finite>::zeros_f32(&ctx, &[2, 2])?;
let _out: TypedTensor<Finite> = add_finite(&ctx, &probs, &residual)?;

// 2. Borrow-checked, single-use affine optimizer update.
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
```
:::

:::details Equivalente en C++20 (`cpp/include/synop/tensor.hpp`, conceptos `requires`)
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

    // COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`
    // auto bad = masked.value().add_finite(fin.value());

    // Compiles: `softmax_mask_safe()` requires `MaskSafeState` -> returns `TypedTensor<FiniteState>`
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value());
        (void)combined;
    }
}
```
:::

---

## 4. PanicFirewall FFI y determinismo con clave

Desenrollar un pánico de Rust a través de `extern "C"` produce comportamiento indefinido (UB), y las cadenas TLS en el heap provocan fallos cuando Unity, UE5 o la JVM invocan `dlclose`/`FreeLibrary`. Por separado, un RNG global mutable rompe la reproducibilidad exacta bit a bit entre workers.

:::cards
@card [FIREWALL] `ffi_guard` (`synop-ffi`)
Envuelve cada punto de entrada `extern "C"` en `catch_unwind(AssertUnwindSafe(f))`, traduciendo errores tipados a `SynopStatus` (`0..6`) y pánicos inesperados a `SYNOP_ERR_PANIC (255)`.

@card [TLS] `ErrorSlot` de 1032B `!needs_drop`
Búfer fijo `#[repr(C)]` `Copy` sin asignaciones en heap ni destructores TLS, consultable con `synop_last_error_code()`, `synop_last_error_utf8(&out_len)` y `synop_clear_last_error()`.

@card [PRNG] Philox-4x32-10 + `RngDomain`
13 dominios explícitos de 64 bits (`PhiloxKey::from_seed_domain`), `fork(id)` criptográfico, rechazo de Lemire (`next_bounded_u32/u64`, `shuffle`) y `next_open01_f64()` de 53 bits en `(0.0, 1.0)`.

@card [TRADUCCIÓN] Elevación automática de RNG
`synop-translate` (`DialectVerifier` y `SourceRewriter`) eleva automáticamente llamadas con estado `torch.randn(...)` a flujos con clave `PhiloxRng` / `jax.random.split`.
:::

:::compare
@col a `ErrorSlot` TLS de 1032 bytes seguro ante `dlclose` (`crates/synop-ffi/src/firewall.rs`)
```rust
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ErrorSlot {
    pub code: SynopStatus, // 4 bytes
    pub len: u32,          // 4 bytes
    pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
}
// Compile-time proof:
// size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
```

@col b `PhiloxRng` separado por dominio y derivación hija (`synop-dtype::rng`)
```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer stream: unaffected by draws in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Lemire Fisher-Yates
```
:::

---

## 5. Referencia técnica

:::details Fronteras `unsafe` auditadas y matriz de invariantes de seguridad
### Fronteras `unsafe` auditadas

| Crate / Módulo frontera | Motivo del `unsafe` | Invariante auditado |
| :--- | :--- | :--- |
| `synop-hal::pal` | Carga dinámica `dlopen` / `dlsym`, consultas de memoria del SO | Punteros de símbolo verificados contra NULL; guardas de época fork |
| `synop-hal::cpu` | Intrínsecos explícitos AVX2+FMA+F16C, slab THP de Linux, `DenormalGuard` MXCSR | Sondeo ISA en runtime antes del despacho; slices con comprobación de límites |
| `synop-hal::accel` | APIs C de CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan, TPU PJRT | Todo puntero de dispositivo envuelto en `DeviceAddr`/`DeviceBacking` |
| `synop-ffi` | Puntos de entrada `extern "C"` para C99/C++20/C#/Java/UE5/Unity | Cada entrada envuelta en `ffi_guard` (`PanicFirewall`) + `NonNull` |
| `synop-node` / `src/python` | Bindings FFI Node-API v9 (`napi-rs`) y PyO3 | Handles validados; pánicos de Rust convertidos a excepciones JS/Python |
| `synop-dist` / `synop-io` / `synop-serve` | `libnccl.so.2` en runtime, E/S mmap de checkpoints, primitivas de pool | Validación de límites + cabeceras mágicas y alineación antes del acceso |

### Resumen de invariantes de seguridad

| Capa | Mecanismo | Aplicación | Sobrecarga en ruta crítica | Crate principal |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, cero `.unwrap()`, veto a `partial_cmp` en `clippy.toml` | Tiempo de compilación | `0` | 12 crates núcleo en Rust puro |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | Compilación + frontera | `0` bytes extra (nicho `NonZero`) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + `ErrorSlot` TLS `Copy` de 1032B | Frontera de runtime | 1 limpieza de celda TLS por llamada FFI | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | Construcción + compilación | `0` (`#[repr(transparent)]`, 4B/8B) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified / MaskSafe / Finite>` (`PhantomData`) | Compilación + entrada | `0` bytes (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | `DeviceNumericStatus` 4B + `VerifiedGrads<'a>` afín + `step_verified` | Pasada fusionada + compilación | `0` pasadas extra de memoria | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + rechazo de Lemire | Construcción + clave explícita | Caché de bloque de 4 palabras (4x menos rondas) | `synop-dtype` |
:::

:::details Newtypes escalares de dominio, códigos C99 y casos límite
### Newtypes escalares de dominio (`synop-dtype::finite`)

| Newtype | Tamaño | Invariante | Utilidades / Constantes | Clase de fallo evitada |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | `NaN`/`Inf` silenciosos en recompensas, pérdidas, recortes; discordancia de hash por `-0.0` |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Corrupción de pérdidas, ventajas o métricas en doble precisión |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | División por cero en `eps` de RMSNorm/Adam, `temperature`, `max_norm` |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | Tasas de aprendizaje, weight decay o pesos KL negativos |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | `p` de dropout, `beta1`/`beta2` de Adam, `top_p` o `lambda` GAE inválidos |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | Log-probabilidades positivas ($p > 1$) o `-Inf` que rompen cocientes GRPO/PPO/DPO |

### Códigos C99 `SynopStatus` y etiquetas `RngDomain`

| Constante | Código | Envoltorios de diagnóstico |
| :--- | :---: | :--- |
| `SYNOP_OK` | `0` | Éxito |
| `SYNOP_ERR_NULL_POINTER` | `1` | C99: `synop_last_error_code()` / `synop_last_error_utf8(&out_len)` / `synop_clear_last_error()` |
| `SYNOP_ERR_INVALID_ARG` | `2` | C++20: `synop::last_error_code()`, `err.message` en `synop::Expected<T>` |
| `SYNOP_ERR_NON_FINITE` | `3` | Consultar `numeric_status_snapshot()` (`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`) y luego `numeric_status_clear()` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | C#: `SynopSafety.LastErrorCode()`, `SynopResult` |
| `SYNOP_ERR_COMPUTE` | `5` | Java 23: `SynopRuntime.lastErrorCode()` |
| `SYNOP_ERR_RL` | `6` | Error en el puente de entrenadores RL |
| `SYNOP_ERR_PANIC` | `255` | Pánico de Rust capturado por `ffi_guard` |

Las 13 etiquetas `RngDomain`: `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG`, `TELEMETRY`.

### Reglas clave para casos límite

- **Filas completas de `-Inf` en `softmax_mask_safe`**: El cálculo estándar `exp(x - max)` produce `exp(-Inf - (-Inf)) = NaN` en filas completamente rellenadas. `softmax_mask_safe` asigna exactamente `0.0` a esas filas y preserva `TypedTensor<Finite>`.
- **`clip_and_verify` frente a `GradScaler::try_unscale_and_verify`**: Use `VerifiedGrads::clip_and_verify` en FP32/BF16 para recorte L2 fusionado y verificación en una sola pasada; use `GradScaler::try_unscale_and_verify` en AMP FP16 para desescalado dinámico, retroceso ante desbordamiento y omisión atómica del paso.
:::

:::details Comandos de verificación
```bash
# 1. Core safety layers: Domain scalars, DeviceBacking, TypedTensor<S>, DeviceNumericStatus, VerifiedGrads
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd

# 2. Enforce workspace clippy.toml ban on partial_cmp
CUDA_VISIBLE_DEVICES= cargo clippy -p synop-dtype -p synop-compute -p synop-autograd -- -D warnings

# 3. FFI PanicFirewall, C++20 (-fno-exceptions -fno-rtti) TypedTensor, C#, and Java 23 parity
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check
```
:::
