# 08 — Polyglot Native Interop & Game / Mobile Engines

SynOP exposes its pure-Rust core across **6 host languages** and **4 game/mobile deployment platforms** from a single compiled native core — with **zero `Python.h`**, **zero V8 C++ headers**, **zero `msvcp140` runtime dependency**, and **100% symbol & POD layout parity**.

---

## 1. Polyglot Parity Matrix

| Language / Platform | Binding Crate / Directory | ABI / Transport | Symbols / PODs | Live RL Trainers | Diagnostics & Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 crates | Direct Rust API | Native 22-crate API | 20 / 20 | Full |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | Full 18-crate + `translate` | 20 / 20 | Full + Jupyter HTML + AST Rewriter |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Pure C Node-API v9 (`napi-rs`) | Full 18-crate + `Symbol.dispose` | 20 / 20 | Full (22 Translate N-API ops) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | Pure C99 `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** PODs | 20 / 20 | Full (20 Translate C99 ops) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT split | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | Full |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Full (`SynopTranslationHub`) |
| **Java 23 (Desktop/Server)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | Full (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI parity + AAR | `SyncVecEnv` live bridge | Core + KMP Fallback |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | Unified KMP API + `SynOPFFI.xcframework` | Unified KMP API | Full (`SynopTranslateKmp`) |

---

## 2. Pure C99 ABI Firewall (`crates/synop-ffi`)

`libsynop_ffi` (`cdylib` + `staticlib`) serves as the single binary foundation for C, C++20, Unreal Engine 5, C#, Unity IL2CPP, Java 23 Panama FFM, Android JNI, and iOS `cinterop`:

- **Panic Firewall**: Every `extern "C"` entry point wraps execution in `catch_unwind` backed by a 1032-byte `Copy`, `dlclose`-safe thread-local error buffer (`synop_last_error_code()`, `synop_last_error_message()`). Rust panics never unwind across FFI.
- **Exact POD Layout Contracts**: All **179** `#[repr(C)]` POD structs are verified simultaneously by:
  - Rust `const _: () = assert!(size_of::<T>() == ...)`
  - C99/C++20 `STATIC_ASSERT(sizeof(...))` (`cpp/include/synop/synop_c*.h`)
  - C# `Unsafe.SizeOf<T>()` (`csharp/SynOP.Tests/`)
  - Java 23 `MemoryLayout.byteSize()` (`jvm/synop-java/`)
- **Zero-Exception C++20 RAII (`cpp/include/synop/`)**:
  - Compiles cleanly under `-fno-exceptions -fno-rtti` (required by Unreal Engine and embedded/game builds).
  - Every handle is an 8-byte move-only RAII wrapper returning `synop::Expected<T, Error>`.
  - Includes compile-time zero-byte `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>`.

---

## 3. Game Engine Integrations

### Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)
- **Macro-Safe Header Hygiene**: Tested under simulated Unreal macro pollution (`check`, `verify`, `TEXT`, `PI`, `MIN`, `MAX`, `UE_LOG`) in `cpp/tests/ue5_adapter_test.cpp`.
- **Clean UHT Split**:
  - `SynopVecEnvBridge.h`: Pure C++20 bridge (compilable outside Unreal Header Tool)
  - `SynopVecEnvComponent.h`: Top-level `UCLASS()` `USynopVecEnvComponent` ActorComponent for Blueprint/C++ RL environments
- **Packaging**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unreal_plugin.sh
  ```

### Unity (`unity/Packages/com.synop.runtime/`)
- **Dual Target**: `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono & IL2CPP AOT) and `.NET 8.0`.
- **IL2CPP AOT Ready**:
  - iOS & WebGL link `libsynop_ffi.a` (`staticlib`) via `[DllImport("__Internal")]`.
  - All RL & diagnostics callbacks use static `[MonoPInvokeCallback]` delegates + `GCHandle` context pinning (zero runtime JIT emit).
  - Zero-GC `Span<float>` / `NativeArray<float>` adapters under `Runtime/Unity/` (verified under `#define UNITY_5_3_OR_NEWER`).
- **Packaging**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  ./scripts/pack_unity_upm.sh
  ```

---

## 4. JVM, Kotlin Multiplatform & Mobile Integrations

### Java 23 Panama FFM (`jvm/synop-java`)
- Zero JNI boilerplate on desktop/server JVMs: binds all **1,759** C99 symbols directly via `java.lang.foreign.Linker` and `MemorySegment`, with deterministic off-heap lifecycle via `Arena` (`AutoCloseable`) and live RL/diagnostics callbacks via `Linker.upcallStub`.

### Android ART JNI & AAR (`jvm/synop-jni`, `jvm/synop-android`)
- Targets Java 17 / Android ART (which does not ship Panama FFM) via a lightweight C99 JNI shim (`74 / 74` methods) using zero-copy `DirectByteBuffer` and a live `JavaVM` `GlobalRef` `SyncVecEnv` RL callback bridge.
- Packaging (requires Android NDK): `./scripts/pack_android_aar.sh`

### Kotlin Multiplatform & iOS (`jvm/synop-kmp`, `ios/`)
- Shared `commonMain` Kotlin API backed by `jvmMain` (Panama FFM), `androidMain` (JNI), and `iosMain` (Kotlin/Native `cinterop` against `synop_c.h` + `libsynop_ffi.a`).
- Packaging (requires macOS Xcode): `./scripts/pack_ios_xcframework.sh`

---

## 5. SSOT Operator Schema Codegen (`synop-xtask`)

All 6 languages stay synchronized with `synop-opschema::CORE_OP_TABLE` via:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

Generated artifacts live under `generated/` (`python/`, `typescript/`, `cpp/`, `csharp/`, `java/`, `kotlin/`).
