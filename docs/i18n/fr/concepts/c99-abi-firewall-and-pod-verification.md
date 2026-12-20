# Qu'est-ce que le pare-feu ABI C99 et la vérification POD en 4 couches ?

:::tldr
- **Objectif** | Comprendre comment `libsynop_ffi` bloque les unwinds Rust, intercepte les pointeurs NULL et les entrées non finies, et verrouille la disposition en octets des structures sur 6 langages.
- **Pipeline** | `Host Call` -> `ffi_guard` (`catch_unwind`) -> `NonNull` / Vérification de domaine -> `Rust Core` -> `ErrorSlot` TLS 1032B
- **Garantie** | Zéro panique traversant l'ABI, TLS `!needs_drop` sûr vis-à-vis de `dlclose`, et 4 couches de vérification de taille POD à la compilation/au test sur `SYNOP_SCHEMA_ABI_VERSION 0x00010300`.
:::

---

## 1. Qu'est-ce que le pare-feu ABI C99 ?

Le **pare-feu ABI C99** est la couche frontière située dans `crates/synop-ffi` qui isole les composants internes Rust derrière une surface `extern "C"` pure (`libsynop_ffi.so` / `libsynop_ffi.a`). Aucune panique Rust, aucun `Result` ni aucun pointeur large (fat pointer) ne traverse jamais cette frontière.

Chaque fonction exportée enveloppe son corps dans `ffi_guard`, retourne un `SynopStatus` (`u32`) à largeur fixe et stocke les diagnostics UTF-8 dans un `ErrorSlot` local au thread. Les hôtes en aval inspectent les erreurs via `synop_last_error_code()` et `synop_last_error_utf8(out_len)`.

:::cards
@card [FIREWALL] `ffi_guard` (`PanicFirewall`)
Exécute les closures à l'intérieur de `catch_unwind(AssertUnwindSafe(f))` et efface les erreurs périmées du thread à l'entrée. Convertit les charges utiles de panique `&str` ou `String` en `SYNOP_ERR_PANIC` (`255`).

@card [TLS] `ErrorSlot` `Copy` de 1032B
Stocke `code: u32`, `len: u32` et `msg: [u8; 1024]` avec un terminateur NUL plafonné à 1023 octets. Vérifie `!needs_drop::<ErrorSlot>()` afin que `dlclose` et `FreeLibrary` n'exécutent jamais de destructeurs sur le tas.

@card [INGRESS] Vérifications `NonNull` sur pointeurs et slices
`require_non_null`, `require_non_null_mut`, `require_slice` et `require_slice_mut` rejettent les pointeurs NULL avec `SYNOP_ERR_NULL_POINTER` (`1`). Les slices de longueur nulle retournent `&[]` en toute sécurité sans déréférencement.

@card [RAII] Handles opaques 8B
`SynopTensorHandle` traverse C sous la forme d'un pointeur opaque de 8 octets adossé à `Box::into_raw`. `synop_tensor_free` et `synop_string_free` sont tous deux des no-ops sûrs pour NULL, analogues au `free` de C.
:::

```mermaid
flowchart TD
    subgraph SSOT["Source unique de vérité (synop-opschema)"]
        ABI["SCHEMA_ABI_VERSION = 0x00010300<br/>63 ops cœur + contrats #[repr(C)] fixes"]:::copper
    end

    subgraph LOCK["Verrou de disposition POD en 4 couches sur 6 langages"]
        L1["Couche 1 : Rust (crates/synop-ffi)<br/>307 assertions size_of + 106 !needs_drop"]:::teal
        L2["Couche 2 : C99 / C++20 (cpp/include)<br/>179 SYNOP_STATIC_ASSERT + 255 static_assert"]:::teal
        L3["Couche 3 : C# / .NET / Unity (csharp)<br/>189 assertions Unsafe.SizeOf&lt;T&gt;()"]:::teal
        L4["Couche 4 : Java 23 Panama / Kotlin (jvm)<br/>180 structLayout + 183 vérifications byteSize()"]:::teal
        NATIVE["Python (PyO3) &amp; TypeScript (napi-rs)<br/>ABI Rust directe + tables d'ops SSOT partagées"]:::copper
    end

    ABI --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    ABI --> NATIVE
```

---

## 2. Pourquoi un `extern "C"` non protégé échoue en production

En Rust, propager (unwind) une panique à travers une frame `extern "C"` constitue un comportement indéfini (UB). Les compilateurs ciblant C99, C++20 (`-fno-exceptions -fno-rtti`), .NET ou la JVM ne peuvent pas interpréter les frames de pile Rust.

Les tampons d'erreur locaux au thread comportent un second danger lorsque les bibliothèques sont déchargées dynamiquement via `dlclose` ou `FreeLibrary`. Si un slot TLS contient une `String` sur le tas dotée d'un destructeur, la terminaison du thread après le déchargement de la bibliothèque peut sauter dans du code non mappé.

:::compare
@col bad `extern "C"` non protégé et TLS sur le tas
- Une panique à l'intérieur de Rust remonte à travers `extern "C"`, provoquant un UB ou un arrêt immédiat du processus.
- Les déréférencements de pointeurs bruts non vérifiés provoquent des segfaults dans les runtimes hôtes (JVM, CLR, Python, C++).
- Les tampons TLS `String` alloués sur le tas enregistrent des destructeurs susceptibles de planter après `dlclose`/`FreeLibrary`.
- Une dérive silencieuse de taille de structure corrompt les champs entre langages lorsqu'un en-tête oublie du padding.

@col good `PanicFirewall` + `ErrorSlot` TLS 1032B `!needs_drop`
- `ffi_guard` intercepte chaque panique et `Err` dans `catch_unwind`, et retourne un `SynopStatus` `u32`.
- Les gardes `NonNull` convertissent chaque pointeur ou slice NULL en `SYNOP_ERR_NULL_POINTER` (`1`).
- `ErrorSlot` est initialisé en `const`, `Copy`, de `1032` octets, et prouvé `!needs_drop` à la compilation.
- Quatre couches de vérification détectent tout écart de taille en octets ou d'alignement à la compilation ou lors des tests.
:::

---

## 3. Suivi d'un appel FFI protégé et verrou POD en 4 couches

Chaque appel FFI suit un protocole déterministe de slot d'erreur. `ffi_guard` efface l'`ErrorSlot` local au thread de l'appelant avant d'entrer dans Rust, garantissant qu'aucun message périmé ne fuite d'un appel à l'autre.

Le tampon compagnon `LAST_ERROR_BUF` (`UnsafeCell<[u8; 1024]>`) conserve de manière synchrone sur le même thread les octets UTF-8 copiés et terminés par NUL. Les pointeurs retournés par `synop_last_error_utf8` restent valides jusqu'à la prochaine erreur FFI sur ce thread.

```mermaid
sequenceDiagram
    autonumber
    participant Host as Hôte (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-compute / rl)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: appel extern "C" (ptrs bruts, scalaires)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt Succès normal
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / non fini / erreur de calcul
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    else Panique Rust interceptée
        Core-->>Firewall: Err(charge utile de panique)
        Firewall->>TLS: set_last_error(255, "Rust panic caught...")
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&amp;len)
    end
```

:::steps
#### 1. Verrouiller les dispositions Rust avec `size_of` et `!needs_drop`
Chaque structure POD `#[repr(C)]` dans `crates/synop-ffi/src/*.rs` porte des vérifications `const _: () = { assert!(core::mem::size_of::<T>() == N); assert!(!core::mem::needs_drop::<T>()); };`. Le crate impose actuellement **307** assertions `size_of` et **106** assertions `!needs_drop` à la compilation.

#### 2. Refléter les dispositions en `_Static_assert` C99 et `static_assert` C++20
`generated/include/synop_abi.h` définit `SYNOP_STATIC_ASSERT(cond, msg)` comme `_Static_assert` en C99 et `static_assert` en C++20. Les en-têtes sous `cpp/include/` imposent **179** vérifications `SYNOP_STATIC_ASSERT` ainsi que **255** vérifications wrapper `static_assert` C++20.

#### 3. Vérifier les structures C# blittables avec `Unsafe.SizeOf<T>()`
Les structures P/Invoke managées dans `csharp/` ne peuvent pas exécuter d'assertions du préprocesseur C. Des tests unitaires tels que `Stage0SmokeTests.cs` exécutent **189** vérifications `Unsafe.SizeOf<T>()` par rapport aux tailles exactes en octets C99.

#### 4. Imposer les dispositions Java 23 Panama via `ValueLayout` et `byteSize()`
`jvm/synop-java/src/main/java/rs/synop/nativeabi/*.java` déclare **180** définitions `MemoryLayout.structLayout(...)` construites à partir de primitives `ValueLayout.*` explicites. Les tests JUnit vérifient **183** égalités exactes `byteSize()` avant d'invoquer les handles downcall.
:::

---

## 4. Référence `SynopStatus` et POD à disposition fixe

:::details Tous les codes `SynopStatus` et exemples POD à disposition fixe vérifiés
| Symbole / Structure | Valeur / Taille | Alignement / Règle | Source / Couche de vérification |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | Retour normal | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | Rejeté par `NonNull::new` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | Index, forme ou capacité tampon hors plage | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | `NaN` ou `±Inf` à l'entrée de domaine/tenseur | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | Correspondance de repli `ComputeError` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | Erreurs RL `framework` conditionnées par feature | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | Intercepté par `catch_unwind` dans `ffi_guard` | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`, `!needs_drop`, msg max 1023B + NUL | `firewall.rs` (`size_of`, `!needs_drop`) |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`; 2 `u32` + 4 drapeaux `u8` | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopVisionBox4` | `16 B` | POD boîte englobante `!needs_drop` | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`; 5 métriques `f64` / `double` | `synop_c.h`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopServeSamplingParams` | `48 B` | POD de configuration d'échantillonnage | `serve.rs`, C# `Unsafe.SizeOf`, Java `ValueLayout` |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | POD de configuration d'entraîneur Flow-GRPO | `rl_trainers.rs` (`size_of`) |
| `SynopVisionLayerCatalog` | `128 B` | Table de tailles des couches vision `!needs_drop` | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | POD d'instantané de métadonnées tenseur | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | POD de résumé de fiche modèle | `model.rs`, `synop_c_model.h`, C# `Unsafe.SizeOf` |
:::
