# 08 — Interopérabilité native polyglotte et moteurs de jeu / mobile

SynOP expose son cœur en Rust pur à travers **6 langages hôtes** et **4 plateformes de déploiement jeu/mobile** à partir d'un unique noyau natif compilé — avec **zéro `Python.h`**, **zéro en-tête C++ V8**, **zéro dépendance au runtime `msvcp140`** et **100 % de parité sur les symboles et dispositions POD**.

---

## 1. Matrice de parité polyglotte

| Langage / Plateforme | Crate / Répertoire de liaison | ABI / Transport | Symboles / POD | Entraîneurs RL actifs | Diagnostics et Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 crates | API Rust directe | API native 22 crates | 20 / 20 | Complet |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | Complet 18 crates + `translate` | 20 / 20 | Complet + HTML Jupyter + AST Rewriter |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Node-API v9 en C pur (`napi-rs`) | Complet 18 crates + `Symbol.dispose` | 20 / 20 | Complet (22 ops N-API Translate) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | `libsynop_ffi` C99 pur | **1,759 / 1,759** · **179 / 179** POD | 20 / 20 | Complet (20 ops C99 Translate) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + séparation UHT | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | Complet |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Complet (`SynopTranslationHub`) |
| **Java 23 (Desktop/Serveur)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | Complet (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | JNI C99 + `DirectByteBuffer` + `JavaVM` `GlobalRef` | Parité JNI **74 / 74** + AAR | Pont actif `SyncVecEnv` | Cœur + repli KMP |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | API KMP unifiée + `SynOPFFI.xcframework` | API KMP unifiée | Complet (`SynopTranslateKmp`) |

---

## 2. Pare-feu ABI C99 pur (`crates/synop-ffi`)

`libsynop_ffi` (`cdylib` + `staticlib`) constitue le socle binaire unique pour C, C++20, Unreal Engine 5, C#, Unity IL2CPP, Java 23 Panama FFM, Android JNI et iOS `cinterop` :

- **Pare-feu anti-panic (`PanicFirewall`)** : chaque point d'entrée `extern "C"` encapsule l'exécution dans `catch_unwind`, adossé à un tampon d'erreur local au thread de 1032 octets, `Copy` et sûr vis-à-vis de `dlclose` (`synop_last_error_code()`, `synop_last_error_message()`). Les panics Rust ne se propagent jamais au-delà de la FFI.
- **Contrats exacts de disposition POD** : l'ensemble des **179** structures POD `#[repr(C)]` sont vérifiées simultanément par :
  - Rust `const _: () = assert!(size_of::<T>() == ...)`
  - C99/C++20 `STATIC_ASSERT(sizeof(...))` (`cpp/include/synop/synop_c*.h`)
  - C# `Unsafe.SizeOf<T>()` (`csharp/SynOP.Tests/`)
  - Java 23 `MemoryLayout.byteSize()` (`jvm/synop-java/`)
- **RAII C++20 sans exceptions (`cpp/include/synop/`)** :
  - Compile proprement sous `-fno-exceptions -fno-rtti` (requis par Unreal Engine et les builds embarqués/jeux).
  - Chaque handle est un wrapper RAII uniquement déplaçable de 8 octets renvoyant `synop::Expected<T, Error>`.
  - Inclut `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` zéro octet vérifié à la compilation.

---

## 3. Intégrations moteurs de jeu

### Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)
- **Hygiène d'en-têtes résistante aux macros** : testé sous pollution simulée de macros Unreal (`check`, `verify`, `TEXT`, `PI`, `MIN`, `MAX`, `UE_LOG`) dans `cpp/tests/ue5_adapter_test.cpp`.
- **Séparation UHT propre** :
  - `SynopVecEnvBridge.h` : pont C++20 pur (compilable en dehors d'Unreal Header Tool)
  - `SynopVecEnvComponent.h` : `ActorComponent` `UCLASS()` `USynopVecEnvComponent` de premier niveau pour environnements RL Blueprint/C++
- **Packaging** :
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unreal_plugin.sh
  ```

### Unity (`unity/Packages/com.synop.runtime/`)
- **Double cible** : `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono et IL2CPP AOT) et `.NET 8.0`.
- **Prêt pour IL2CPP AOT** :
  - iOS et WebGL lient `libsynop_ffi.a` (`staticlib`) via `[DllImport("__Internal")]`.
  - Tous les callbacks RL et diagnostics utilisent des délégués statiques `[MonoPInvokeCallback]` + épinglage de contexte `GCHandle` (zéro émission JIT au runtime).
  - Adaptateurs zéro GC `Span<float>` / `NativeArray<float>` sous `Runtime/Unity/` (vérifiés sous `#define UNITY_5_3_OR_NEWER`).
- **Packaging** :
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unity_upm.sh
  ```

---

## 4. Intégrations JVM, Kotlin Multiplatform et mobile

### Java 23 Panama FFM (`jvm/synop-java`)
- Zéro code répétitif JNI sur les JVM desktop/serveur : lie directement les **1,759** symboles C99 via `java.lang.foreign.Linker` et `MemorySegment`, avec cycle de vie hors tas déterministe via `Arena` (`AutoCloseable`) et callbacks RL/diagnostics en direct via `Linker.upcallStub`.

### Android ART JNI et AAR (`jvm/synop-jni`, `jvm/synop-android`)
- Cible Java 17 / Android ART (qui n'embarque pas Panama FFM) via une fine couche JNI C99 (`74 / 74` méthodes) reposant sur `DirectByteBuffer` zéro copie et un pont de callbacks RL `SyncVecEnv` actif par `JavaVM` `GlobalRef`.
- Packaging (requiert Android NDK) : `./scripts/pack_android_aar.sh`

### Kotlin Multiplatform et iOS (`jvm/synop-kmp`, `ios/`)
- API Kotlin partagée `commonMain` adossée à `jvmMain` (Panama FFM), `androidMain` (JNI) et `iosMain` (Kotlin/Native `cinterop` sur `synop_c.h` + `libsynop_ffi.a`).
- Packaging (requiert macOS Xcode) : `./scripts/pack_ios_xcframework.sh`

---

## 5. Génération de code SSOT pour les schémas d'opérateurs (`synop-xtask`)

Les 6 langages restent synchronisés avec `synop-opschema::CORE_OP_TABLE` via :

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

Les artefacts générés résident dans `generated/` (`python/`, `typescript/`, `cpp/`, `csharp/`, `java/`, `kotlin/`).
