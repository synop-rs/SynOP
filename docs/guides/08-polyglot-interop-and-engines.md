# 08 — Polyglot Native Interop & Game / Mobile Engines

SynOP exposes its pure-Rust compute, numeric safety, diagnostics, RL, and central-hub transpiler core across **6 host languages** and **4 game/mobile deployment platforms** from a single compiled native engine—with **zero `Python.h`**, **zero V8 C++ headers**, **zero `msvcp140` runtime dependency**, and **100% symbol & POD layout parity**.

This manual walks through the C99 ABI firewall at the heart of SynOP, followed by step-by-step build, memory lifecycle, error handling, callback, packaging, and troubleshooting instructions for every supported language and engine.

---

## 1. Complete 6-Language + 4-Engine Parity Matrix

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

```mermaid
flowchart LR
    CORE["Pure-Rust SynOP Core (22 Crates)"] --> PY["PyO3 0.23<br/>Python (.venv / torch)"]
    CORE --> NAPI["Node-API v9<br/>TypeScript (@synop-rs/synop)"]
    CORE --> FFI["Pure C99 ABI Firewall<br/>libsynop_ffi (cdylib + staticlib)<br/>1,759 symbols · 179 PODs"]

    FFI --> CPP["C99 & C++20<br/>(-fno-exceptions -fno-rtti)"]
    CPP --> UE5["Unreal Engine 5.3+<br/>SynOP.uplugin"]
    FFI --> CS["C# / .NET 8 & netstandard2.1<br/>Unity UPM (Mono + IL2CPP)"]
    FFI --> JAVA["Java 23 Panama FFM<br/>(jvm/synop-java)"]
    FFI --> JNI["Android ART JNI + AAR<br/>(jvm/synop-jni / synop-android)"]
    FFI --> IOS["iOS XCFramework<br/>(cinterop + libsynop_ffi.a)"]
    JAVA & JNI & IOS --> KMP["Kotlin Multiplatform<br/>(jvm/synop-kmp commonMain)"]
```

---

## 2. Deep Dive into the Pure C99 ABI Firewall (`crates/synop-ffi`)

`libsynop_ffi` (built simultaneously as `cdylib` and `staticlib`) is the single native binary backing C99, C++20, Unreal Engine 5, C#/.NET, Unity IL2CPP, Java 23 Panama FFM, Android JNI, and iOS `cinterop`. Three non-negotiable engineering guarantees make it safe inside game engines, JVMs, and mobile sandboxes.

### 2.1 `PanicFirewall` & `dlclose`-Safe TLS Error Slot (`crates/synop-ffi/src/firewall.rs`)

Unwinding a Rust panic across `extern "C"` is immediate Undefined Behavior. Every one of the **1,759** exported C symbols executes inside `ffi_guard(...)`:

1. **Clear & Trap**: Clears the calling thread's error slot, then runs the FFI body inside `std::panic::catch_unwind(AssertUnwindSafe(...))`.
2. **Fixed-Width `SynopStatus` (`uint32_t`)**: Maps `Ok(())`, domain errors, NULL pointers, non-finite floats, and caught panics into deterministic status codes:
   - `SYNOP_OK = 0` · `SYNOP_ERR_NULL_POINTER = 1` · `SYNOP_ERR_INVALID_ARG = 2` · `SYNOP_ERR_NON_FINITE = 3` · `SYNOP_ERR_OUT_OF_DOMAIN = 4` · `SYNOP_ERR_COMPUTE = 5` · `SYNOP_ERR_RL = 6` · `SYNOP_ERR_PANIC = 255`.
3. **1032-Byte `dlclose`-Safe `Copy` TLS Buffer**: Error context lives in a `#[repr(C)]` `Copy` struct (`!needs_drop`, compile-time asserted `size_of::<ErrorSlot>() == 1032`: `code: u32`, `len: u32`, `msg: [u8; 1024]`). Because no TLS destructor runs when a worker thread exits, dynamically unloading `libsynop_ffi.so` via `dlclose`/`FreeLibrary` (Unreal Editor hot-reload, Unity Editor domain reload) never segfaults.
4. **C99 Error Inspection Symbols**:
   - `SynopStatus synop_last_error_code(void)` — returns the thread's last status code.
   - `const char* synop_last_error_utf8(size_t* out_len)` — returns a NUL-terminated UTF-8 diagnostic message pointer valid until the next FFI error on that thread (high-level bindings expose this as `.message` / `ErrorInfo`).
   - `void synop_clear_last_error(void)` — clears the calling thread's error slot.

| `SynopStatus` Constant | Code | Trigger Condition | Recommended Host Action |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | Call succeeded | Read output buffers / handles safely |
| `SYNOP_ERR_NULL_POINTER` | `1` | `NULL` passed to a required pointer or non-empty slice | Fix caller marshaling / buffer allocation |
| `SYNOP_ERR_INVALID_ARG` | `2` | Bad shape, rank, dialect name, or malformed JSON | Surface `synop_last_error_utf8` to user |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` or `±Inf` rejected at finite ingress / math boundary | Inspect upstream inputs or use `MaskSafe` ingress |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | Domain scalar violation (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | Clamp/validate hyperparameter before FFI call |
| `SYNOP_ERR_COMPUTE` | `5` | Kernel or HAL execution error | Inspect `synop_numeric_status_snapshot` & error text |
| `SYNOP_ERR_RL` | `6` | RL trainer, rollout buffer, or env callback failure | Check callback return code & env dimensions |
| `SYNOP_ERR_PANIC` | `255` | Rust panic trapped at the `PanicFirewall` boundary | Log bug report; host process remains alive and safe |

### 2.2 Four-Layer POD Layout Verification

All **179** `#[repr(C)]` POD structs are size-locked simultaneously across four languages so any field or alignment drift fails at compile/test time:

| Verification Layer | Exact Mechanism | Sample Locked POD Sizes |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | `Unsafe.SizeOf<T>()` assertions (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (all 179 PODs) |
| **Java 23 Panama (`jvm/synop-java/`)** | `MemoryLayout.byteSize()` assertions | All 179 `StructLayout`s verified against C99 headers |

### 2.3 Memory Ownership & Deterministic Cleanup Contract

- **Physical NULL Rejection**: Every pointer parameter passes through `NonNull::new` before dereference; `NULL` cleanly returns `SYNOP_ERR_NULL_POINTER`.
- **Rust-Owned UTF-8 Strings**: Every `char** out_*` string allocated by Rust **must** be released via `synop_string_free(char* ptr)`—never host `free()`.
- **Opaque 8-Byte Handles**: Every opaque handle (`SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, trainer handles, diagnostics monitors) is released by its paired `*_free` function (`NULL` is a safe no-op):

```c
#include <stdio.h>
#include "synop/synop_c.h"
#include "synop/synop_c_translate.h"

int main(void) {
    char* dialects_json = NULL;
    SynopStatus st = synop_translate_supported_dialects_json(&dialects_json);
    if (st != SYNOP_OK) {
        size_t err_len = 0;
        const char* msg = synop_last_error_utf8(&err_len);
        fprintf(stderr, "SynOP error %u: %.*s\n", st, (int)err_len, msg);
        return 1;
    }
    printf("Dialects: %s\n", dialects_json);
    synop_string_free(dialects_json); /* Always release Rust heap strings via synop_string_free */
    return 0;
}
```

---

## 3. Step-by-Step Guide per Language & Game/Mobile Engine

### 3.1 Python (`PyO3 0.23` + `maturin`)

- **Build & Install**:
  ```bash
  CUDA_VISIBLE_DEVICES= uv run maturin develop --release
  ```
- **GIL Management & 33-DType Interop**: Compute-heavy Rust entry points release the Python GIL (`py.allow_threads(...)`), allowing multi-threaded Python workers to scale across cores. `Tensor.tolist()` and buffer ingress support all **33 SynOP DTypes** (`F32`, `F64`, `F16`, `BF16`, `FP8`, integer, and quantized formats) with strict finiteness validation.
- **Zero-Dep Core vs Live ML Integration**:
  - The zero-dep `.venv` executes **100% of SynOP**—core compute, diagnostics, all 20 RL trainers, `synop.translate` canonical hub, `HubOracle`, and `SourceRewriter`—without `torch` or `transformers`.
  - Installing `torch` and `transformers` enables live `verify_pytorch_equivalence` and `verify_huggingface_live` parity gates.
  ```python
  import synop
  from synop import translate as st

  t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
  assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
  dialects = st.supported_dialects()             # Zero external ML deps required
  ```
- **Memory & Error Lifecycle**: PyO3 `#[pyclass]` wrappers tie native Rust `Arc`/box drops to Python object finalization; Rust errors map to typed Python exceptions (`ValueError`, `RuntimeError`) with zero raw segfaults.
- **Common Gotchas**:
  - Never mix `pip install` into a `uv`-managed environment; always use `uv run maturin develop`.
  - Prefix CPU test commands with `CUDA_VISIBLE_DEVICES=` when a GPU training job is active on the same machine.

### 3.2 TypeScript / JavaScript (`@synop-rs/synop`, Node-API v9)

- **Build & Native Staging**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
  SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
  cd ts && npm run build && npm test
  ```
  `ts/scripts/stage-native.mjs` copies `target/<profile>/libsynop_node.{so,dylib,dll}` to `ts/synop_node.node` and copies `generated/ts/synop_opschema.ts` to `ts/src/_opschema_generated.ts`.
- **Zero-Copy `Float32Array` & TC39 `using` / `Symbol.dispose`**: Numeric APIs accept and return `Float32Array` directly over Node-API v9 typed-array buffers (zero V8 C++ header coupling). Every native handle (`Tensor`, diagnostics monitors, RL trainers) implements `[Symbol.dispose]()` for deterministic off-heap release:
  ```ts
  import { Tensor, compute, translate } from "@synop-rs/synop";

  {
    using a = Tensor.fromF32Finite(new Float32Array([1, 2, 3, 4]), [2, 2]);
    using b = Tensor.fromF32Finite(new Float32Array([5, 6, 7, 8]), [2, 2]);
    using c = compute.matmul(a, b);
    console.log("matmul:", c.toFloat32Array());
  } // Deterministic Rust drop on block exit — zero GC lag

  const dialects = translate.SynopTranslateHub.supportedDialects();
  ```
- **Error Handling & Typing**: All `SynopStatus` failures throw standard JS `Error` objects carrying the Rust diagnostic message; the entire package passes strict `tsc --noEmit`.
- **Common Gotchas**:
  - Do not reference a `using` handle after leaving its block (or after calling `.dispose()`); SynOP guards against use-after-free and throws immediately.
  - Pass `SYNOP_PROFILE=release` to `stage-native.mjs` for release binaries (defaults to `debug`).

### 3.3 C99 & C++20 (`cpp/include/synop/`)

- **Build & CMake Integration**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
  ```
  Integrate into any CMake project:
  ```cmake
  target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
  target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
  ```
- **`-fno-exceptions -fno-rtti` RAII, `Expected<T>` & Zero-Byte `TypedTensor`**:
  - All C99 headers pass `gcc -std=c99 -Wall -Wextra -Werror -pedantic`; all C++20 headers pass `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`.
  - Every handle (`synop::Tensor`, `synop::translate::OwnedCString`) is an 8-byte move-only RAII wrapper.
  - Fallible functions return `synop::Expected<T>` (value `T` or a fixed 288-byte `synop::ErrorInfo` populated via `synop_last_error_utf8`).
  - `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` encodes numeric safety at compile time with **0 bytes of runtime overhead** (`sizeof(TypedTensor<S>) == 8`):
  ```cpp
  #include "synop/tensor.hpp"

  auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
  auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
  if (!logits || !mask) {
      std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
  }
  ```
- **Common Gotchas**: Never allow C++ exceptions to unwind out of C callbacks passed to `libsynop_ffi`; mark callbacks `noexcept` and return a `SynopStatus` error code.

### 3.4 Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)

- **Macro Hygiene**: Unreal's `CoreMinimal.h` and `Windows.h` define 15 notoriously invasive macros (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`). `cpp/tests/ue5_adapter_test.cpp` compiles and runs all 4 UE5 plugin headers with every one of those macros pre-defined before inclusion.
- **Clean UHT Split (`Source/SynOPRuntime/Public/`)**:
  - `SynopVecEnvBridge.h`: Pure C++20 `synop::unreal::ISynopVecEnvHandler` and `FSynopVecEnvBridge` (compiles standalone without Unreal Header Tool; executes callbacks synchronously on the game/simulation thread with zero hidden threads).
  - `SynopVecEnvComponent.h`: Top-level `UCLASS()` `USynopVecEnvComponent : public UActorComponent, public synop::unreal::ISynopVecEnvHandler` ready for Blueprint/C++ actors:
  ```cpp
  UCLASS(ClassGroup = (SynOP), meta = (BlueprintSpawnableComponent))
  class UMyAgentEnvComponent : public USynopVecEnvComponent {
      GENERATED_BODY()
  public:
      synop::Expected<void> OnResetEnv(size_t EnvIndex, std::optional<uint64_t> Seed, std::span<float> OutObs) noexcept override {
          std::fill(OutObs.begin(), OutObs.end(), 0.0f);
          return {};
      }
      synop::Expected<synop::rl::EnvStepOutput> OnStepEnv(size_t EnvIndex, std::span<const float> Action, std::span<float> OutObs) noexcept override {
          // Step Unreal simulation on game thread and fill OutObs + reward/terminated/truncated
          return synop::rl::EnvStepOutput{/*reward=*/1.0f, /*terminated=*/false, /*truncated=*/false};
      }
  };
  ```
- **Packaging & Installation**:
  ```bash
  # Validates SynOP.uplugin, builds synop-ffi (release), stages C/C++20 headers + synop_abi.h + native libs
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
  # Optional flags: --skip-rust (re-stage existing libs) | --debug (stage target/debug)
  ```
  The script populates `unreal/Plugins/SynOP/Source/ThirdParty/SynOPFFI/` (`Include/synop/`, `GeneratedInclude/synop_abi.h`, `Lib/`). Copy `unreal/Plugins/SynOP/` into `<YourUE5Project>/Plugins/SynOP/`, enable `"SynOP"` in your `.uproject`, and regenerate Visual Studio / Rider / Xcode project files.
- **Common Gotchas**: Always keep `*.generated.h` as the final `#include` in UHT headers, and let `EndPlay()` call `Bridge.Shutdown()` before PIE (Play-In-Editor) teardown.

### 3.5 C# / .NET (`netstandard2.1` + `net8.0`) & Unity UPM (`com.synop.runtime`)

- **Dual Target & IL2CPP AOT Linking**:
  - Compiles cleanly for both `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono & IL2CPP AOT) and `.NET 8.0`.
  - `SynopNativeLib.LibName` automatically selects `[DllImport("__Internal")]` under `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` (linking `libsynop_ffi.a` statically into the IL2CPP build) and `"synop_ffi"` everywhere else.
- **IL2CPP-Safe Callbacks & Zero-GC `Span<float>` / `NativeArray<float>`**:
  - Every RL/diagnostics callback is routed through static `[AOT.MonoPInvokeCallback(typeof(...))]` trampolines paired with `GCHandle` context pinning (zero runtime JIT emit; `GCHandle.Free()` runs automatically inside `drop_fn`).
  - Subclass `SynopVecEnvBehaviour` (`Runtime/Unity/SynopVecEnvBehaviour.cs`) for drop-in Unity RL environments, or use `SynopUnityExtensions` (`#if UNITY_5_3_OR_NEWER`) for zero-GC Burst/Jobs `NativeArray<float>` transfers:
  ```csharp
  using SynOP.Core;
  using SynOP.Rl;
  using SynOP.Safety;
  using SynOP.Unity;
  using Unity.Collections;

  public sealed class CartPoleEnv : SynopVecEnvBehaviour {
      protected override SynopUnitResult OnResetEnv(int envIndex, ulong? seed, Span<float> obsOut) {
          obsOut.Clear();
          return SynopUnitResult.Ok();
      }
      protected override SynopResult<EnvStepOutput> OnStepEnv(int envIndex, ReadOnlySpan<float> action, Span<float> nextObsOut) {
          nextObsOut.Clear();
          return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(reward: 1.0f, terminated: false, truncated: false));
      }
  }

  // Zero-GC Unity NativeArray<float> round-trip (Unity Jobs / Burst friendly)
  using var obsTensor = SynopUnityExtensions.FromNativeArrayFinite(nativeObs, stackalloc long[] { 1, 8 }).Unwrap();
  obsTensor.CopyF32ToNativeArray(nativeOut);
  ```
- **Packaging & Installing in Unity**:
  ```bash
  # Checks zero .asmdef same-directory collisions, builds synop-ffi + SynOP.dll, stages into UPM
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
  # Optional flags: --skip-rust | --skip-dotnet | --debug
  ```
  In Unity Package Manager, click **Add package from disk…** and choose `unity/Packages/com.synop.runtime/package.json`.
- **Common Gotchas**: Never pass an instance lambda directly as a native function pointer under IL2CPP; keep Unity-only scripts inside `Runtime/Unity/` (with `SynOP.Unity.asmdef`) to prevent `.asmdef` collisions with `SynOP.dll`.

### 3.6 Java 23 Panama FFM (`jvm/synop-java`)

- **Build & Test**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cd jvm && ./gradlew :synop-java:test
  ```
- **Zero-JNI Architecture & Deterministic Lifecycle**:
  - Binds all **1,759** C99 symbols and **179** `StructLayout`s directly via `java.lang.foreign.Linker`, `MethodHandle`, and `MemorySegment`—zero C JNI boilerplate.
  - Short-lived calls allocate inside `try (Arena arena = Arena.ofConfined())` and release Rust heap strings via `synop_string_free` in `finally` blocks.
  - `SyncVecEnv` pins `Linker.upcallStub` callbacks in an owned `Arena.ofShared()`. On `close()`, it **frees the native Rust handle first** (so Rust invokes `drop_fn` while upcall stubs are still valid) and **then** closes the callback `Arena`:
  ```java
  // 1. Live RL SyncVecEnv with Linker.upcallStub callbacks
  try (SyncVecEnv env = SyncVecEnv.create(4, 8, 2, resetFn, stepFn).unwrap()) {
      VecEnvStepResult step = env.step(actions).unwrap();
      System.out.println("rewards=" + step.rewards().length);
  }

  // 2. Central Hub Transpiler (uses Arena.ofConfined() + synop_string_free internally)
  SynopResult<String> dialects = SynopTranslate.supportedDialectsJson();
  if (!dialects.isOk()) {
      throw new IllegalStateException("SynOP FFI error: " + dialects.error().message());
  }
  ```
- **Common Gotchas**: Pass `--enable-native-access=ALL-UNNAMED` on JDK 23+; never close a shared callback `Arena` before closing the owning native handle.

### 3.7 Android ART JNI & AAR (`jvm/synop-jni`, `jvm/synop-android`)

- **Why JNI on Android**: Android ART targets Java 17 and does not include JDK 23 Panama FFM. `jvm/synop-jni` wraps `libsynop_ffi.so` with a compact C99 JNI bridge (**74 / 74** parity methods):
  - **Zero-Copy `DirectByteBuffer`**: Uses `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())` (`GetDirectBufferAddress`) to exchange floats without per-step array copies.
  - **Live `JavaVM` + `GlobalRef` `SyncVecEnv` Bridge**: `SynopJniBridge` attaches a JNI `GlobalRef` to your `SynopEnvCallback` (`onReset`, `onStep`) and releases it cleanly when the native environment handle is freed:
  ```java
  SynopEnvCallback cb = new SynopEnvCallback() {
      @Override public int onReset(int envIdx, boolean hasSeed, long seed, float[] outObs) {
          java.util.Arrays.fill(outObs, 0.0f);
          return SynopJniBridge.SYNOP_OK;
      }
      @Override public int onStep(int envIdx, float[] action, float[] outObs, float[] outRewardAndFlags) {
          outRewardAndFlags[OUT_REWARD_INDEX] = 1.0f;
          outRewardAndFlags[OUT_TERMINATED_INDEX] = 0.0f;
          outRewardAndFlags[OUT_TRUNCATED_INDEX] = 0.0f;
          return SynopJniBridge.SYNOP_OK;
      }
  };
  ```
- **Packaging the Android AAR**:
  ```bash
  # Prerequisites: ANDROID_NDK_HOME set, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
  ./scripts/pack_android_aar.sh                 # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
  cd jvm && ./gradlew :synop-android:assembleRelease
  ```
- **Common Gotchas**: Heap-backed `ByteBuffer.allocate(...)` fails direct-address extraction—always use `allocateDirect(...)`; pass `--arm64-only` to `pack_android_aar.sh` for faster device builds, and close `SyncVecEnv` in `Activity.onDestroy`.

### 3.8 Kotlin Multiplatform & iOS (`jvm/synop-kmp`, `ios/`)

- **`commonMain` `expect` / `actual` Architecture**:
  `jvm/synop-kmp/src/commonMain/kotlin/rs/synop/kmp/` declares one shared Kotlin API (`SynopTranslateKmp`, tensors, diagnostics, RL) implemented by three platform actuals:
  - `jvmMain` → delegates to `:synop-java` (Java 23 Panama FFM).
  - `androidMain` → delegates to `:synop-jni` + pure-Kotlin layout/equivalence kernels for `SynopTranslateKmp`.
  - `iosMain` → binds `libsynop_ffi.a` + all 18 ISO C99 headers (`cpp/include/synop/synop_c*.h`) directly via Kotlin/Native `cinterop`.
  ```kotlin
  // Shared commonMain code — compiles identically for JVM, Android, and iOS
  val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
  val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
  ```
- **Packaging `SynOPFFI.xcframework` (macOS + Xcode required)**:
  ```bash
  # Prerequisites: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
  ./scripts/pack_ios_xcframework.sh
  # Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
  ```
- **Common Gotchas**: `xcodebuild -create-xcframework` runs on macOS only (Linux CI compiles and verifies `jvmMain` and `androidMain` with `kotlinc -Werror`); wrap Kotlin objects passed into `iosMain` C callbacks with `kotlinx.cinterop.StableRef.create(obj)` and dispose in `drop_fn`.

---

## 4. SSOT 6-Language Operator Schema Codegen (`synop-xtask`)

All 6 host languages stay locked to one Single Source of Truth—`synop-opschema::CORE_OP_TABLE` and `SCHEMA_ABI_VERSION`—via `crates/synop-xtask`. Never hand-edit files under `generated/`.

### Step-by-Step Workflow for Adding a New Operator

1. **Register the operator once** in `crates/synop-opschema/` (`CORE_OP_TABLE`), bumping `SCHEMA_ABI_VERSION` if the wire layout changes.
2. **Run the 6-language generator**:
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
   ```
   This atomically regenerates all 6 language schema artifacts:
   - `generated/include/synop_abi.h` — C99, C++20, Unreal Engine 5, iOS `cinterop`
   - `generated/python/synop_opschema.py` — Python
   - `generated/ts/synop_opschema.ts` — TypeScript (synced to `ts/src/_opschema_generated.ts` by `stage-native.mjs`)
   - `generated/csharp/SynopOpSchema.g.cs` — C# / .NET / Unity UPM
   - `generated/java/SynopOpSchema.java` — Java 23 / Android JNI
   - `generated/kotlin/SynopOpSchema.kt` — Kotlin Multiplatform
3. **Refresh staged engine packages**: Run `node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh`, and `./scripts/pack_unity_upm.sh` as needed.
4. **Verify zero drift (CI Gate)**:
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
   ```
   If any generated schema file diverges from `CORE_OP_TABLE`, `--check` exits non-zero immediately before downstream language test suites run.

---

## 5. End-to-End Polyglot Verification Checklist

Before cutting a release or modifying any C99 symbol/POD, run the full polyglot verification suite locally (keeping `CUDA_VISIBLE_DEVICES=` set whenever GPU runs are active):

```bash
# 1. SSOT schema drift gate & Rust core + FFI crates
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= RUSTFLAGS="-D warnings" cargo test -p synop-ffi -p synop-translate

# 2. C99 (-pedantic) & C++20 (-fno-exceptions -fno-rtti) + UE5 macro-pollution tests
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure

# 3. Python (zero-dep .venv)
CUDA_VISIBLE_DEVICES= uv run pytest

# 4. TypeScript (Node-API v9 + strict tsc)
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
(cd ts && npm run build && npm test)

# 5. C# / .NET / Unity (netstandard2.1 + net8.0 + Unsafe.SizeOf POD checks)
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release

# 6. Java 23 Panama FFM + Kotlin Multiplatform (jvmMain + androidMain -Werror)
(cd jvm && ./gradlew :synop-java:test :synop-kmp:jvmTest :synop-kmp:compileDebugKotlinAndroid)
```

Every layer validates the exact same compiled Rust core—so when all six gates pass, you have end-to-end ABI, layout, memory-safety, and numerical parity across desktop, server, web, Unreal Engine 5, Unity, Android, and iOS.
