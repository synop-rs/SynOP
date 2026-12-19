# 08 — Polyglotte native Interoperabilität & Spiel- / Mobil-Engines

SynOP stellt seinen reinen Rust-Kern für **6 Host-Sprachen** und **4 Spiel-/Mobil-Zielplattformen** aus einem einzigen kompilierten nativen Kern bereit — mit **null `Python.h`**, **null V8-C++-Headern**, **null `msvcp140`-Laufzeitabhängigkeit** und **100 % Symbol- und POD-Layout-Parität**.

---

## 1. Polyglotte Paritätsmatrix

| Sprache / Plattform | Binding-Crate / Verzeichnis | ABI / Transport | Symbole / PODs | Live-RL-Trainer | Diagnostik & Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 Crates | Direkte Rust-API | Native 22-Crate-API | 20 / 20 | Vollständig |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | Vollständige 18-Crate + `translate` | 20 / 20 | Vollständig + Jupyter-HTML + AST-Rewriter |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Reines C Node-API v9 (`napi-rs`) | Vollständige 18-Crate + `Symbol.dispose` | 20 / 20 | Vollständig (22 Translate-N-API-Ops) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | Reines C99 `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** PODs | 20 / 20 | Vollständig (20 Translate-C99-Ops) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT-Split | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | Vollständig |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Vollständig (`SynopTranslationHub`) |
| **Java 23 (Desktop/Server)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | Vollständig (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI-Parität + AAR | `SyncVecEnv` Live-Brücke | Core + KMP-Fallback |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | Einheitliche KMP-API + `SynOPFFI.xcframework` | Einheitliche KMP-API | Vollständig (`SynopTranslateKmp`) |

---

## 2. Reine C99-ABI-Firewall (`crates/synop-ffi`)

`libsynop_ffi` (`cdylib` + `staticlib`) bildet das gemeinsame binäre Fundament für C, C++20, Unreal Engine 5, C#, Unity IL2CPP, Java 23 Panama FFM, Android JNI und iOS `cinterop`:

- **Panic-Firewall**: Jeder `extern "C"`-Einstiegspunkt umschließt die Ausführung mit `catch_unwind`, gestützt durch einen 1032-Byte-`Copy`-, `dlclose`-sicheren Thread-lokalen Fehlerpuffer (`synop_last_error_code()`, `synop_last_error_message()`). Rust-Panics wickeln niemals über FFI-Grenzen ab.
- **Exakte POD-Layout-Verträge**: Alle **179** `#[repr(C)]`-POD-Structs werden gleichzeitig verifiziert durch:
  - Rust `const _: () = assert!(size_of::<T>() == ...)`
  - C99/C++20 `STATIC_ASSERT(sizeof(...))` (`cpp/include/synop/synop_c*.h`)
  - C# `Unsafe.SizeOf<T>()` (`csharp/SynOP.Tests/`)
  - Java 23 `MemoryLayout.byteSize()` (`jvm/synop-java/`)
- **Zero-Exception C++20 RAII (`cpp/include/synop/`)**:
  - Kompiliert sauber unter `-fno-exceptions -fno-rtti` (erforderlich für Unreal Engine sowie Embedded- und Game-Builds).
  - Jedes Handle ist ein 8-Byte-Move-Only-RAII-Wrapper mit Rückgabetyp `synop::Expected<T, Error>`.
  - Enthält das Zero-Byte-Compile-Time-`synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>`.

---

## 3. Spiel-Engine-Integrationen

### Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)
- **Makrosichere Header-Hygiene**: Getestet unter simulierter Unreal-Makro-Verschmutzung (`check`, `verify`, `TEXT`, `PI`, `MIN`, `MAX`, `UE_LOG`) in `cpp/tests/ue5_adapter_test.cpp`.
- **Saubere UHT-Trennung**:
  - `SynopVecEnvBridge.h`: Reine C++20-Brücke (kompilierbar außerhalb des Unreal Header Tool)
  - `SynopVecEnvComponent.h`: Top-Level-`UCLASS()` `USynopVecEnvComponent` ActorComponent für Blueprint-/C++-RL-Umgebungen
- **Paketierung**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unreal_plugin.sh
  ```

### Unity (`unity/Packages/com.synop.runtime/`)
- **Duales Ziel**: `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono & IL2CPP AOT) sowie `.NET 8.0`.
- **IL2CPP-AOT-bereit**:
  - iOS & WebGL linken `libsynop_ffi.a` (`staticlib`) über `[DllImport("__Internal")]`.
  - Sämtliche RL- und Diagnostik-Callbacks nutzen statische `[MonoPInvokeCallback]`-Delegates + `GCHandle`-Kontext-Pinning (kein Laufzeit-JIT-Emit).
  - Zero-GC-Adapter für `Span<float>` / `NativeArray<float>` unter `Runtime/Unity/` (verifiziert unter `#define UNITY_5_3_OR_NEWER`).
- **Paketierung**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unity_upm.sh
  ```

---

## 4. JVM-, Kotlin-Multiplatform- & Mobil-Integrationen

### Java 23 Panama FFM (`jvm/synop-java`)
- Null JNI-Boilerplate auf Desktop-/Server-JVMs: Bindet alle **1,759** C99-Symbole direkt über `java.lang.foreign.Linker` und `MemorySegment`, mit deterministischem Off-Heap-Lebenszyklus via `Arena` (`AutoCloseable`) und Live-RL-/Diagnostik-Callbacks über `Linker.upcallStub`.

### Android ART JNI & AAR (`jvm/synop-jni`, `jvm/synop-android`)
- Zielt auf Java 17 / Android ART (das kein Panama FFM mitliefert) über einen schlanken C99-JNI-Shim (`74 / 74` Methoden) mit Zero-Copy-`DirectByteBuffer` und einer Live-`JavaVM`-`GlobalRef`-`SyncVecEnv`-RL-Callback-Brücke.
- Paketierung (erfordert Android NDK): `./scripts/pack_android_aar.sh`

### Kotlin Multiplatform & iOS (`jvm/synop-kmp`, `ios/`)
- Gemeinsame `commonMain`-Kotlin-API, gestützt durch `jvmMain` (Panama FFM), `androidMain` (JNI) und `iosMain` (Kotlin/Native `cinterop` gegen `synop_c.h` + `libsynop_ffi.a`).
- Paketierung (erfordert macOS Xcode): `./scripts/pack_ios_xcframework.sh`

---

## 5. SSOT Operator-Schema-Codegen (`synop-xtask`)

Alle 6 Sprachen bleiben mit `synop-opschema::CORE_OP_TABLE` synchronisiert über:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

Die generierten Artefakte liegen unter `generated/` (`python/`, `typescript/`, `cpp/`, `csharp/`, `java/`, `kotlin/`).
