# 08 — Polyglot Native Interop & Game / Mobile Engines

:::tldr
- **Goal** | Run SynOP's pure-Rust compute, safety, diagnostics, 24 live post-training/RL trainers, calibrated decisions, looped-model/DLoop primitives, and transpiler across **7 host languages** (**Rust, Python, TypeScript, C99/C++20, C#/Unity, Java 23/Kotlin, Go**) and 4 game/mobile engines from one compiled native core.
- **Order** | Understand the C99 ABI firewall -> follow the `synop-xtask` SSOT codegen loop -> integrate your language or engine playbook -> run the 7-gate polyglot CI suite.
- **Guarantee** | Zero `Python.h`, zero V8 C++ headers, zero `msvcp140`, **1,842** C99 symbols, **185** size-locked PODs, and a `dlclose`-safe 1032B TLS `PanicFirewall`.
:::

## 1. Bridge Topology & ABI Firewall

One 22-crate Rust core fans out through three native bridges (`PyO3 0.23`, `Node-API v9`, and `libsynop_ffi` built as both `cdylib` and `staticlib`) to every supported desktop, server, game, and mobile runtime.

```mermaid
flowchart TD
    CORE["Pure-Rust SynOP Core<br/>22 Crates · Zero External Deps"]:::copper

    subgraph BRIDGES["Native Bridges (Zero Python.h / V8 Headers)"]
        PYB["PyO3 0.23<br/>Python Extension"]
        NAPIB["Node-API v9<br/>libsynop_node"]
        FFIB["libsynop_ffi (C99 ABI)<br/>1,842 Symbols · 185 PODs"]:::safe
    end

    subgraph HOSTS["7 Host Languages"]
        PY["Python 3.10+<br/>33 DTypes · Zero-Dep"]
        TS["TypeScript / Node 20<br/>Float32Array · using"]
        CPP["C99 &amp; C++20<br/>-fno-exceptions -fno-rtti"]
        CS["C# / .NET 8<br/>netstandard2.1 · P/Invoke"]
        JVM["Java 23 &amp; Kotlin (KMP)<br/>Panama · JNI · cinterop"]
        GO["Go 1.22+ (cgo)<br/>defer Close() · FiniteTensor"]
    end

    subgraph ENGINES["4 Game &amp; Mobile Engines"]
        UE5["Unreal Engine 5.3+<br/>SynOP.uplugin · UHT Split"]
        UNITY["Unity 2022.3+ UPM<br/>Mono + IL2CPP __Internal"]
        ANDROID["Android ART AAR<br/>74 JNI Ops · DirectBuf"]
        IOS["iOS XCFramework<br/>SynOPFFI.xcframework"]
    end

    CORE --> PYB
    CORE --> NAPIB
    CORE --> FFIB

    PYB --> PY
    NAPIB --> TS
    FFIB --> CPP
    FFIB --> CS
    FFIB --> JVM
    FFIB --> GO

    CPP --> UE5
    CS --> UNITY
    JVM --> ANDROID
    JVM --> IOS
```

Every C99 entry point in `crates/synop-ffi` enforces three hard ABI contracts so game editors, JVMs, Go servers, and mobile sandboxes never crash across the native boundary.

:::cards
@card [ZERO-PANIC] `PanicFirewall` (`firewall.rs`)
All 1,842 C99 symbols execute inside `ffi_guard(...)` (`std::panic::catch_unwind(AssertUnwindSafe(...))`), mapping every failure or panic to fixed-width `SynopStatus` (`uint32_t`: `0..6` or `255`).

@card [DLCLOSE-SAFE] 1032B `!needs_drop` TLS `ErrorSlot`
Error details live in a `#[repr(C)]` `Copy` struct (`code: u32`, `len: u32`, `msg: [u8; 1024]`) with no TLS destructor—safe for UE5 hot-reload and Unity Editor domain reload via `dlclose`/`FreeLibrary`.

@card [4-LAYER LOCK] 185 Size-Verified PODs
Every `#[repr(C)]` POD is compile/test-asserted simultaneously in Rust (`size_of`), C99/C++20 (`SYNOP_STATIC_ASSERT`), C# (`Unsafe.SizeOf`), and Java 23 Panama (`MemoryLayout.byteSize`), and consumed directly by Go cgo via `cpp/include/synop/synop_c*.h`.
:::

---

## 2. FFI Call & Cleanup Sequence

Every C99 call clears thread-local error state, traps panics before returning across `extern "C"`, and relies on deterministic paired frees (`synop_string_free` / `*_free`).

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host Runtime
    participant Firewall as PanicFirewall
    participant Core as Rust Core
    participant TLS as ErrorSlot TLS

    Host->>Firewall: Call C99 symbol (libsynop_ffi)
    Firewall->>TLS: Clear 1032B Copy slot (!needs_drop)
    Firewall->>Core: NonNull check + catch_unwind
    Core-->>Firewall: Ok(result) or Err / trapped panic
    Firewall->>TLS: On error: store SynopStatus + UTF-8 msg
    Firewall-->>Host: Return SynopStatus (0..6 or 255)
    Host->>TLS: synop_last_error_utf8(&len) if != SYNOP_OK
    Host->>Firewall: synop_string_free / *_free (cleanup)
```

### Adding a New Operator via `synop-xtask` SSOT Codegen

All 6 host languages stay locked to `synop-opschema::CORE_OP_TABLE` and `SCHEMA_ABI_VERSION`. Never hand-edit files under `generated/`.

:::steps
#### 1. Edit `synop-opschema`
Register the operator once in `crates/synop-opschema/` (`CORE_OP_TABLE`) and bump `SCHEMA_ABI_VERSION` if the wire layout changes.

#### 2. Run `synop-xtask codegen`
Atomically regenerate all 6 language schema artifacts:
- `generated/include/synop_abi.h` (C99, C++20, UE5, iOS `cinterop`)
- `generated/python/synop_opschema.py` (Python)
- `generated/ts/synop_opschema.ts` (TypeScript, synced to `ts/src/_opschema_generated.ts`)
- `generated/csharp/SynopOpSchema.g.cs` (C# / .NET / Unity UPM)
- `generated/java/SynopOpSchema.java` (Java 23 / Android JNI)
- `generated/kotlin/SynopOpSchema.kt` (Kotlin Multiplatform)

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
```

#### 3. Stage Engine Packages & Verify `--check`
Sync staged bindings (`node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh`, `./scripts/pack_unity_upm.sh`) and run the CI zero-drift gate:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

#### 4. Run the 7-Language Parity Suite
Execute Rust `synop-ffi`/`synop-translate`, CTest (`-pedantic` + `-fno-exceptions -fno-rtti`), Python `pytest`, Node 20 `npm test`, `dotnet test`, Gradle `:synop-java:test` + `:synop-kmp`, and Go `go test -v ./...` (commands in Deep Reference).
:::

---

## 3. Language & Engine Integration Playbooks

Select your target runtime below for build commands, memory/error lifecycles, copy-paste code, and platform gotchas.

:::tabs group=lang
@tab [py] Python
**Transport**: `PyO3 0.23` + `maturin` (`src/python/`, `python/synop/`). Heavy kernels release the GIL (`py.allow_threads(...)`), `Tensor.tolist()` supports all **33 SynOP DTypes**, and `.venv` runs 100% of SynOP with zero external ML dependencies (installing `torch` + `transformers` enables live `verify_pytorch_equivalence` and `verify_huggingface_live`).

```bash
CUDA_VISIBLE_DEVICES= uv run maturin develop --release
```

```python
import synop
from synop import translate as st

t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
dialects = st.supported_dialects()             # Zero external ML deps required
```

- **Lifecycle & Errors**: `#[pyclass]` ties Rust drops to Python object finalization; Rust errors map to `ValueError` / `RuntimeError`.
- **Gotchas**: Never mix `pip install` into a `uv`-managed `.venv`; prefix CPU tests with `CUDA_VISIBLE_DEVICES=` when GPU runs are active.

@tab [ts] TypeScript
**Transport**: Pure C Node-API v9 (`crates/synop-node`, `@synop-rs/synop`, zero V8 C++ headers). Accepts and returns zero-copy `Float32Array` buffers and implements TC39 `using` / `[Symbol.dispose]()` on all handles.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
cd ts && npm run build && npm test
```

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

- **Lifecycle & Errors**: `stage-native.mjs` copies `target/<profile>/libsynop_node.{so,dylib,dll}` to `ts/synop_node.node` and syncs `generated/ts/synop_opschema.ts` -> `ts/src/_opschema_generated.ts`. `SynopStatus` failures throw JS `Error`; package passes strict `tsc --noEmit`.
- **Gotchas**: Referencing a disposed `using` handle throws immediately; set `SYNOP_PROFILE=release` for release binaries (defaults to `debug`).

@tab [cpp] C99 / C++20
**Transport**: Pure C99 `libsynop_ffi` + header-only C++20 (`cpp/include/synop/`). Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
```

```cmake
target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
```

```cpp
#include "synop/tensor.hpp"

auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
if (!logits || !mask) {
    std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
}
```

- **Lifecycle & Errors**: 8-byte move-only RAII handles (`synop::Tensor`, `synop::translate::OwnedCString`), `synop::Expected<T>` carrying a fixed 288B `synop::ErrorInfo`, and zero-byte compile-time `TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` (`sizeof == 8`).
- **Gotchas**: Mark native C callbacks `noexcept` and return a `SynopStatus` code—never unwind C++ exceptions across `libsynop_ffi`.

@tab [ue5] Unreal Engine 5
**Transport**: `unreal/Plugins/SynOP/` (UE 5.3+, C++20 `-fno-exceptions -fno-rtti`). All 4 plugin headers pass `cpp/tests/ue5_adapter_test.cpp` with all 15 invasive Unreal/Windows macros pre-defined (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`).

```bash
# Validates SynOP.uplugin, builds synop-ffi (release), stages headers + synop_abi.h + native libs
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
# Optional flags: --skip-rust | --debug
```

**Clean UHT Split**: `SynopVecEnvBridge.h` provides pure C++20 `ISynopVecEnvHandler` / `FSynopVecEnvBridge` (synchronous on the game thread, zero hidden threads); `SynopVecEnvComponent.h` wraps it in a Blueprint-spawnable `UCLASS()`.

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
        return synop::rl::EnvStepOutput{/*reward=*/1.0f, /*terminated=*/false, /*truncated=*/false};
    }
};
```

- **Install**: Copy `unreal/Plugins/SynOP/` (populated under `Source/ThirdParty/SynOPFFI/{Include/synop,GeneratedInclude/synop_abi.h,Lib}`) into `<Project>/Plugins/SynOP/`, enable `"SynOP"` in `.uproject`, and regenerate project files.
- **Gotchas**: Keep `*.generated.h` as the final `#include`; call `Bridge.Shutdown()` in `EndPlay()` before PIE teardown.

@tab [cs] C# / Unity
**Transport**: P/Invoke targeting `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono & IL2CPP AOT) and `net8.0` (`csharp/`, `unity/Packages/com.synop.runtime/`). `SynopNativeLib.LibName` switches to `[DllImport("__Internal")]` under `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` (static `libsynop_ffi.a`) and `"synop_ffi"` elsewhere.

```bash
# Checks zero .asmdef collisions, builds synop-ffi + SynOP.dll, stages UPM package
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
# Optional flags: --skip-rust | --skip-dotnet | --debug
```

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

// Zero-GC Unity NativeArray<float> round-trip (#if UNITY_5_3_OR_NEWER, Jobs/Burst friendly)
using var obsTensor = SynopUnityExtensions.FromNativeArrayFinite(nativeObs, stackalloc long[] { 1, 8 }).Unwrap();
obsTensor.CopyF32ToNativeArray(nativeOut);
```

- **Install & Callbacks**: Add `unity/Packages/com.synop.runtime/package.json` via Unity Package Manager (**Add package from disk...**). Static `[AOT.MonoPInvokeCallback(typeof(...))]` trampolines pin context via `GCHandle` (freed in `drop_fn`).
- **Gotchas**: Never pass instance lambdas as native function pointers under IL2CPP; keep Unity scripts in `Runtime/Unity/` (`SynOP.Unity.asmdef`) to avoid `.asmdef` collisions with `SynOP.dll`.

@tab [java] Java 23 FFM
**Transport**: JDK 23 Panama FFM (`jvm/synop-java`) binding C99 symbols and `StructLayout`s directly via `java.lang.foreign.Linker`, `MethodHandle`, and `MemorySegment`—zero C JNI code.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
cd jvm && ./gradlew :synop-java:test
```

```java
// 1. Live RL SyncVecEnv with Linker.upcallStub callbacks in owned Arena.ofShared()
try (SyncVecEnv env = SyncVecEnv.create(4, 8, 2, resetFn, stepFn).unwrap()) {
    VecEnvStepResult step = env.step(actions).unwrap();
    System.out.println("rewards=" + step.rewards().length);
}

// 2. Central Hub Transpiler (uses Arena.ofConfined() + synop_string_free in finally)
SynopResult<String> dialects = SynopTranslate.supportedDialectsJson();
if (!dialects.isOk()) {
    throw new IllegalStateException("SynOP FFI error: " + dialects.error().message());
}
```

- **Lifecycle**: `SyncVecEnv.close()` frees the native Rust handle **first** (so Rust invokes `drop_fn` while upcall stubs stay alive), then closes the callback `Arena`.
- **Gotchas**: Pass `--enable-native-access=ALL-UNNAMED` on JDK 23+; never close a shared callback `Arena` before closing its owning native handle.

@tab [android] Android AAR
**Transport**: Compact C99 JNI bridge (`jvm/synop-jni`, `jvm/synop-android`, **74 / 74** JNI parity methods) for Android ART Java 17 (no Panama FFM). Uses zero-copy `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())` (`GetDirectBufferAddress`) and `JavaVM` + `GlobalRef` for `SyncVecEnv` callbacks.

```bash
# Requires: ANDROID_NDK_HOME, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
./scripts/pack_android_aar.sh          # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
cd jvm && ./gradlew :synop-android:assembleRelease
```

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

- **Gotchas**: Heap-backed `ByteBuffer.allocate(...)` fails direct-address extraction—always use `allocateDirect(...)`; pass `--arm64-only` to `pack_android_aar.sh` for faster device iteration, and close `SyncVecEnv` in `Activity.onDestroy`.

@tab [kmp] KMP / iOS
**Transport**: `jvm/synop-kmp` `commonMain` `expect`/`actual` backed by `jvmMain` (`:synop-java` Panama FFM), `androidMain` (`:synop-jni` + pure-Kotlin `SynopTranslateKmp` layout/equivalence kernels), and `iosMain` (`libsynop_ffi.a` + all 18 ISO C99 headers `cpp/include/synop/synop_c*.h` via Kotlin/Native `cinterop`).

```bash
# Requires: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
./scripts/pack_ios_xcframework.sh
# Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
```

```kotlin
// Shared commonMain code — compiles identically for JVM, Android, and iOS
val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
```

- **Gotchas**: `xcodebuild -create-xcframework` runs on macOS only (Linux CI compiles `jvmMain` and `androidMain` with `kotlinc -Werror`); wrap Kotlin objects passed into `iosMain` C callbacks with `kotlinx.cinterop.StableRef.create(obj)` and dispose in `drop_fn`.

@tab [go] Go (cgo)
**Transport**: Standard Go 1.22+ `cgo` module `github.com/synop-rs/SynOP/go` (`go/synop`) linking directly against `libsynop_ffi` and the pure C99 headers in `cpp/include/synop/synop_c*.h` + `generated/include/synop_abi.h`.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi
cd go && CUDA_VISIBLE_DEVICES= go test -v ./...
```

```go
package main

import (
	"fmt"
	"log"

	"github.com/synop-rs/SynOP/go/synop"
)

func main() {
	// 1. Idiomatic RAII (`defer Close()`) + compile-time FiniteTensor / MaskSafeTensor typestate.
	fin, err := synop.NewFiniteTensorFromFloat32([]float32{1.0, 2.0, 0.5, 1.5}, []int64{2, 2})
	if err != nil {
		log.Fatal(err)
	}
	defer fin.Close()

	mask, err := synop.CausalMaskF32(2)
	if err != nil {
		log.Fatal(err)
	}
	defer mask.Close()

	masked, err := synop.ApplyAdditiveMask(fin, mask)
	if err != nil {
		log.Fatal(err)
	}
	defer masked.Close()

	probs, err := masked.SoftmaxMaskSafe()
	if err != nil {
		log.Fatal(err)
	}
	defer probs.Close()

	// 2. Layer 5 Calibrated Decision Scoring, Newton Temperature Calibration & Escalation Gate.
	temp, err := synop.FitTemperatureNewton(
		[]float64{2.5, -0.5, -0.2, 2.0}, 2, 2, []int{0, 1}, 64,
	)
	if err != nil {
		log.Fatal(err)
	}
	candProbs, summary, err := synop.ScoreDecisionCandidates([]float64{2.2, -0.3}, temp, nil)
	if err != nil {
		log.Fatal(err)
	}
	gate, err := synop.EvaluateEscalationGate(candProbs, 0.70, 0.15, 0.65)
	if err != nil {
		log.Fatal(err)
	}

	// 3. Layer 6 RLCD Proper Scoring Loss & Bounded Reward.
	rlcdProbs, _, rlcd, err := synop.CalibratedDecisionLoss(
		[]float64{2.2, -0.3}, []float64{1.9, -0.1}, 0, synop.ScoringHybrid, 0.05, temp,
	)
	if err != nil {
		log.Fatal(err)
	}
	reward, err := synop.RlcdReward(rlcdProbs, 0, synop.ScoringBrier)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("fast_accept=%v conf=%.3f rlcd_loss=%.4f reward=%.4f\n",
		gate.FastAccepted, summary.Confidence, rlcd.TotalLoss, reward)
}
```

- **Lifecycle & Errors**: Every opaque native handle (`Tensor`, `FiniteTensor`, `MaskSafeTensor`, `DecodeGraphBucketRunner`) implements `io.Closer` (`Close() error`, idempotent and nil-safe) for deterministic `defer t.Close()` cleanup without relying on GC finalizers. Non-`SYNOP_OK` statuses pin the goroutine (`runtime.LockOSThread()`) across the FFI call and thread-local `synop_last_error_utf8` read, returning `*synop.Error` compatible with `errors.Is(err, synop.ErrNonFinite)`.
- **Gotchas**: Requires `CGO_ENABLED=1` and a C99 compiler; for release binaries outside `go test`, export `LD_LIBRARY_PATH=$PWD/target/release` (Linux) or `DYLD_LIBRARY_PATH=$PWD/target/release` (macOS).
:::

---

## 4. Deep Reference

:::details Complete 7-Language & 4-Engine Parity Matrix (1,842 Symbols, 185 PODs)
| Language / Platform | Binding Crate / Directory | ABI / Transport | Symbols / PODs | Live Post-Training / RL | Diagnostics & Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 crates | Direct Rust API | Native 22-crate API | 24 / 24 (12 RL + 12 SFT/Align/Distill incl. `DepthDistillationTrainer`) | Full |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | Zero-NumPy 18-crate + GDP/AdaLN/DLoop/LastLoop/DepthDistill + Decision/RLCD | 20 callback trainers + masked/RLCD/DepthDistill ops | Full + Jupyter HTML + AST Rewriter |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Pure C Node-API v9 (`napi-rs`) | Full 18-crate + `Symbol.dispose` + GDP/AdaLN/DLoop/LastLoop/DepthDistill + Decision/RLCD | 20 callback trainers + masked/RLCD/DepthDistill ops | Full (22 Translate N-API ops) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | Pure C99 `libsynop_ffi` | **1,842 / 1,842** · **185 / 185** PODs | 20 C99 callback trainers + masked/RLCD/DepthDistill ops | Full (20 Translate C99 ops) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT split | **1,842 / 1,842** + `USynopVecEnvComponent` | 20 C99 callback trainers + masked/RLCD/DepthDistill ops | Full |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | C99 P/Invoke + `Unsafe.SizeOf` POD locks + GDP/DLoop/LastLoop/DepthDistill | 20 IL2CPP callback trainers | Full (`SynopTranslationHub`) |
| **Java 23 (Desktop/Server)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | Panama FFM + `StructLayout` POD locks + GDP/DLoop/LastLoop/DepthDistill | 20 `upcallStub` trainers | Full (`SynopTranslate`) |
| **Go (Server / CLI)** | `go/` (`github.com/synop-rs/SynOP/go`, `go/synop`) | Go 1.22+ `cgo` over `libsynop_ffi` + `synop_c*.h` | **187** Go API symbols covering **101** verified C99 FFI symbols (`defer Close()`, Safety, Quant/FP8/GDP/AdaLN, DLoop, LastLoop KV, Decision) | Masked surrogates + RLCD + Elastic Depth Distillation | Full 20-op `synop-translate` Hub |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI parity + AAR | `SyncVecEnv` live bridge | Core + KMP Fallback |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | Unified KMP API + `SynOPFFI.xcframework` | Unified KMP API | Full (`SynopTranslateKmp`) |
:::

:::details 4-Layer POD Verification & Memory Ownership Contract
### `SynopStatus` Codes & Error Inspection Symbols

Thread-local inspection symbols: `SynopStatus synop_last_error_code(void)`, `const char* synop_last_error_utf8(size_t* out_len)` (NUL-terminated UTF-8 valid until the next error on that thread), and `void synop_clear_last_error(void)`.

| `SynopStatus` Constant | Code | Trigger Condition | Recommended Host Action |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | Call succeeded | Read output buffers / handles safely |
| `SYNOP_ERR_NULL_POINTER` | `1` | `NULL` passed to a required pointer or non-empty slice | Fix caller marshaling / buffer allocation |
| `SYNOP_ERR_INVALID_ARG` | `2` | Bad shape, rank, dialect name, or malformed JSON | Surface `synop_last_error_utf8` to user |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` or `+/-Inf` rejected at finite ingress / math boundary | Inspect upstream inputs or use `MaskSafe` ingress |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | Domain scalar violation (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | Clamp/validate hyperparameter before FFI call |
| `SYNOP_ERR_COMPUTE` | `5` | Kernel or HAL execution error | Inspect `synop_numeric_status_snapshot` & error text |
| `SYNOP_ERR_RL` | `6` | RL trainer, rollout buffer, or env callback failure | Check callback return code & env dimensions |
| `SYNOP_ERR_PANIC` | `255` | Rust panic trapped at the `PanicFirewall` boundary | Log bug report; host process stays alive |

### 4-Layer POD Size Locks (185 Structs)

| Verification Layer | Exact Mechanism | Sample Locked POD Sizes |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopServeCalibrationMetrics` = `56B` · `SynopRlCalibratedLossResult` = `80B` · `SynopDepthDistillationResult` = `56B` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | `Unsafe.SizeOf<T>()` assertions (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (1:1 C99 ABI lock) |
| **Java 23 Panama (`jvm/synop-java/`)** | `MemoryLayout.byteSize()` assertions | `StructLayout` sizes verified against C99 headers |

### Ownership Rules & Minimal C99 Example

- **Physical NULL rejection**: Every pointer passes through `NonNull::new`; `NULL` returns `SYNOP_ERR_NULL_POINTER`.
- **Rust-owned UTF-8 strings**: Free every `char** out_*` allocation with `synop_string_free(char* ptr)`—never host `free()`.
- **Opaque 8-byte handles**: Free `SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, trainer handles, and diagnostics monitors via paired `*_free` (`NULL` is a safe no-op).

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
    synop_string_free(dialects_json);
    return 0;
}
```
:::

:::details Full Polyglot CI Verification Commands
Run all 7 gates locally before cutting a release or changing any C99 symbol/POD (keep `CUDA_VISIBLE_DEVICES=` set whenever GPU runs are active):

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

# 7. Go (cgo on libsynop_ffi)
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && (cd go && CUDA_VISIBLE_DEVICES= go test -v ./...)
```
:::
