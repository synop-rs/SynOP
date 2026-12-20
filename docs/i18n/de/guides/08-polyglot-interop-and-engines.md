# 08 — Polyglotte native Interop & Game- / Mobile-Engines

:::tldr
- **Ziel** | SynOPs reinen Rust-Kern für Compute, Sicherheit, Diagnostik, 20 RL-Trainer und den Transpiler in 6 Host-Sprachen und 4 Game-/Mobile-Engines aus einer kompilierten nativen Bibliothek ausführen.
- **Reihenfolge** | C99-ABI-Firewall verstehen -> `synop-xtask`-SSOT-Codegen-Zyklus befolgen -> Sprach- oder Engine-Playbook integrieren -> 6-Gate-Polyglot-CI-Suite ausführen.
- **Garantie** | Kein `Python.h`, keine V8-C++-Header, kein `msvcp140`, 1.759 C99-Symbole, 179 größenfixierte PODs und eine `dlclose`-sichere 1032B-TLS-`PanicFirewall`.
:::

## 1. Brücken-Topologie & ABI-Firewall

Ein einziger 22-Crate-Rust-Kern fächert über drei native Brücken (`PyO3 0.23`, `Node-API v9` und `libsynop_ffi` als `cdylib` sowie `staticlib`) in jede unterstützte Desktop-, Server-, Game- und Mobile-Laufzeit auf.

```mermaid
flowchart TD
    CORE["Reiner Rust-SynOP-Kern<br/>22 Crates · Null externe Deps"]:::copper

    subgraph BRIDGES["Native Brücken (Ohne Python.h / V8-Header)"]
        PYB["PyO3 0.23<br/>Python-Erweiterung"]
        NAPIB["Node-API v9<br/>libsynop_node"]
        FFIB["libsynop_ffi (C99-ABI)<br/>1.759 Symbole · 179 PODs"]:::safe
    end

    subgraph HOSTS["6 Host-Sprachen"]
        PY["Python 3.10+<br/>33 DTypes · Zero-Dep"]
        TS["TypeScript / Node 20<br/>Float32Array · using"]
        CPP["C99 &amp; C++20<br/>-fno-exceptions -fno-rtti"]
        CS["C# / .NET 8<br/>netstandard2.1 · P/Invoke"]
        JVM["Java 23 &amp; Kotlin (KMP)<br/>Panama · JNI · cinterop"]
    end

    subgraph ENGINES["4 Game- &amp; Mobile-Engines"]
        UE5["Unreal Engine 5.3+<br/>SynOP.uplugin · UHT-Split"]
        UNITY["Unity 2022.3+ UPM<br/>Mono + IL2CPP __Internal"]
        ANDROID["Android ART AAR<br/>74 JNI-Ops · DirectBuf"]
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

    CPP --> UE5
    CS --> UNITY
    JVM --> ANDROID
    JVM --> IOS
```

Jeder C99-Einstiegspunkt in `crates/synop-ffi` erzwingt drei harte ABI-Verträge, damit Game-Editoren, JVMs und mobile Sandboxen an der nativen Grenze niemals abstürzen.

:::cards
@card [ZERO-PANIC] `PanicFirewall` (`firewall.rs`)
Alle 1.759 C99-Symbole laufen innerhalb von `ffi_guard(...)` (`std::panic::catch_unwind(AssertUnwindSafe(...))`) und bilden jeden Fehler oder jede Panic auf festbreites `SynopStatus` (`uint32_t`: `0..6` oder `255`) ab.

@card [DLCLOSE-SAFE] 1032B `!needs_drop` TLS `ErrorSlot`
Fehlerdetails liegen in einer `#[repr(C)]`-`Copy`-Struct (`code: u32`, `len: u32`, `msg: [u8; 1024]`) ohne TLS-Destruktor — sicher für UE5-Hot-Reload und Unity-Editor-Domain-Reload via `dlclose`/`FreeLibrary`.

@card [4-LAYER LOCK] 179 größenverifizierte PODs
Jede `#[repr(C)]`-POD wird gleichzeitig in Rust (`size_of`), C99/C++20 (`SYNOP_STATIC_ASSERT`), C# (`Unsafe.SizeOf`) und Java 23 Panama (`MemoryLayout.byteSize`) zur Compile-/Testzeit geprüft.
:::

---

## 2. FFI-Aufruf- & Bereinigungssequenz

Jeder C99-Aufruf leert den threadlokalen Fehlerzustand, fängt Panics vor der Rückkehr über `extern "C"` ab und setzt auf deterministische gepaarte Freigaben (`synop_string_free` / `*_free`).

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host-Runtime
    participant Firewall as PanicFirewall
    participant Core as Rust-Kern
    participant TLS as ErrorSlot TLS

    Host->>Firewall: C99-Symbol aufrufen (libsynop_ffi)
    Firewall->>TLS: 1032B Copy-Slot leeren (!needs_drop)
    Firewall->>Core: NonNull-Prüfung + catch_unwind
    Core-->>Firewall: Ok(Ergebnis) oder Err / abgefangene Panic
    Firewall->>TLS: Bei Fehler: SynopStatus + UTF-8-Text speichern
    Firewall-->>Host: SynopStatus zurückgeben (0..6 oder 255)
    Host->>TLS: synop_last_error_utf8(&len) wenn != SYNOP_OK
    Host->>Firewall: synop_string_free / *_free (Freigabe)
```

### Neuen Operator über `synop-xtask`-SSOT-Codegen ergänzen

Alle 6 Host-Sprachen bleiben an `synop-opschema::CORE_OP_TABLE` und `SCHEMA_ABI_VERSION` gekoppelt. Bearbeiten Sie Dateien unter `generated/` niemals manuell.

:::steps
#### 1. `synop-opschema` bearbeiten
Registrieren Sie den Operator einmalig in `crates/synop-opschema/` (`CORE_OP_TABLE`) und erhöhen Sie `SCHEMA_ABI_VERSION`, falls sich das Wire-Layout ändert.

#### 2. `synop-xtask codegen` ausführen
Regenerieren Sie atomar alle 6 Sprach-Schema-Artefakte:
- `generated/include/synop_abi.h` (C99, C++20, UE5, iOS `cinterop`)
- `generated/python/synop_opschema.py` (Python)
- `generated/ts/synop_opschema.ts` (TypeScript, synchronisiert nach `ts/src/_opschema_generated.ts`)
- `generated/csharp/SynopOpSchema.g.cs` (C# / .NET / Unity UPM)
- `generated/java/SynopOpSchema.java` (Java 23 / Android JNI)
- `generated/kotlin/SynopOpSchema.kt` (Kotlin Multiplatform)

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
```

#### 3. Engine-Pakete stagen & `--check` verifizieren
Synchronisieren Sie gestagte Bindungen (`node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh`, `./scripts/pack_unity_upm.sh`) und führen Sie das CI-Zero-Drift-Gate aus:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

#### 4. 6-Sprachen-Paritäts-Suite ausführen
Starten Sie Rust `synop-ffi`/`synop-translate`, CTest (`-pedantic` + `-fno-exceptions -fno-rtti`), Python `pytest`, Node 20 `npm test`, `dotnet test` sowie Gradle `:synop-java:test` + `:synop-kmp` (Befehle in der Detailreferenz).
:::

---

## 3. Sprach- & Engine-Integrations-Playbooks

Wählen Sie unten Ihre Ziel-Laufzeit für Build-Befehle, Speicher-/Fehler-Lebenszyklen, direkt lauffähigen Code und Plattform-Fallstricke.

:::tabs group=lang
@tab [py] Python
**Transport**: `PyO3 0.23` + `maturin` (`src/python/`, `python/synop/`). Rechenintensive Kernel geben den GIL frei (`py.allow_threads(...)`), `Tensor.tolist()` unterstützt alle **33 SynOP-DTypes**, und `.venv` betreibt 100 % von SynOP ohne externe ML-Abhängigkeiten (mit installiertem `torch` + `transformers` werden Live-`verify_pytorch_equivalence` und `verify_huggingface_live` freigeschaltet).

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

- **Lebenszyklus & Fehler**: `#[pyclass]` koppelt Rust-Drops an die Python-Objektfreigabe; Rust-Fehler werden auf `ValueError` / `RuntimeError` abgebildet.
- **Fallstricke**: Mischen Sie niemals `pip install` in ein von `uv` verwaltetes `.venv`; setzen Sie `CUDA_VISIBLE_DEVICES=` vor CPU-Tests, wenn GPU-Jobs laufen.

@tab [ts] TypeScript
**Transport**: Reines C-Node-API v9 (`crates/synop-node`, `@synop-rs/synop`, ohne V8-C++-Header). Akzeptiert und liefert Zero-Copy-`Float32Array`-Puffer und implementiert TC39 `using` / `[Symbol.dispose]()` auf allen Handles.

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

- **Lebenszyklus & Fehler**: `stage-native.mjs` kopiert `target/<profile>/libsynop_node.{so,dylib,dll}` nach `ts/synop_node.node` und synchronisiert `generated/ts/synop_opschema.ts` -> `ts/src/_opschema_generated.ts`. `SynopStatus`-Fehler werfen JS-`Error`; das Paket besteht striktes `tsc --noEmit`.
- **Fallstricke**: Der Zugriff auf ein bereits freigegebenes `using`-Handle wirft sofort; setzen Sie `SYNOP_PROFILE=release` für Release-Binaries (Standard ist `debug`).

@tab [cpp] C99 / C++20
**Transport**: Reines C99 `libsynop_ffi` + Header-only-C++20 (`cpp/include/synop/`). Besteht `gcc -std=c99 -Wall -Wextra -Werror -pedantic` und `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`.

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

- **Lebenszyklus & Fehler**: 8-Byte Move-only-RAII-Handles (`synop::Tensor`, `synop::translate::OwnedCString`), `synop::Expected<T>` mit festem 288B-`synop::ErrorInfo` und Zero-Byte-Compile-Time-`TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` (`sizeof == 8`).
- **Fallstricke**: Kennzeichnen Sie native C-Callbacks als `noexcept` und geben Sie einen `SynopStatus`-Code zurück — lassen Sie niemals C++-Exceptions über `libsynop_ffi` entweichen.

@tab [ue5] Unreal Engine 5
**Transport**: `unreal/Plugins/SynOP/` (UE 5.3+, C++20 `-fno-exceptions -fno-rtti`). Alle 4 Plugin-Header bestehen `cpp/tests/ue5_adapter_test.cpp` mit allen 15 invasiven Unreal-/Windows-Makros vordefiniert (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`).

```bash
# Validates SynOP.uplugin, builds synop-ffi (release), stages headers + synop_abi.h + native libs
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
# Optional flags: --skip-rust | --debug
```

**Sauberer UHT-Split**: `SynopVecEnvBridge.h` liefert reines C++20-`ISynopVecEnvHandler` / `FSynopVecEnvBridge` (synchron auf dem Game-Thread, ohne versteckte Threads); `SynopVecEnvComponent.h` kapselt es in einer Blueprint-fähigen `UCLASS()`.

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

- **Installation**: Kopieren Sie `unreal/Plugins/SynOP/` (bestückt unter `Source/ThirdParty/SynOPFFI/{Include/synop,GeneratedInclude/synop_abi.h,Lib}`) nach `<Project>/Plugins/SynOP/`, aktivieren Sie `"SynOP"` in `.uproject` und regenerieren Sie die Projektdateien.
- **Fallstricke**: Belassen Sie `*.generated.h` als letztes `#include`; rufen Sie `Bridge.Shutdown()` in `EndPlay()` vor dem PIE-Abbau auf.

@tab [cs] C# / Unity
**Transport**: P/Invoke für `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono & IL2CPP AOT) und `net8.0` (`csharp/`, `unity/Packages/com.synop.runtime/`). `SynopNativeLib.LibName` schaltet unter `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` auf `[DllImport("__Internal")]` (statisches `libsynop_ffi.a`) und sonst auf `"synop_ffi"`.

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

- **Installation & Callbacks**: Binden Sie `unity/Packages/com.synop.runtime/package.json` über den Unity Package Manager (**Add package from disk...**) ein. Statische `[AOT.MonoPInvokeCallback(typeof(...))]`-Trampoline pinnen Kontext über `GCHandle` (Freigabe in `drop_fn`).
- **Fallstricke**: Übergeben Sie unter IL2CPP niemals Instanz-Lambdas als native Funktionszeiger; legen Sie Unity-Skripte in `Runtime/Unity/` (`SynOP.Unity.asmdef`) ab, um `.asmdef`-Kollisionen mit `SynOP.dll` zu vermeiden.

@tab [java] Java 23 FFM
**Transport**: JDK 23 Panama FFM (`jvm/synop-java`) bindet alle **1.759** C99-Symbole und **179** `StructLayout`s direkt über `java.lang.foreign.Linker`, `MethodHandle` und `MemorySegment` — ganz ohne C-JNI-Code.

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

- **Lebenszyklus**: `SyncVecEnv.close()` gibt das native Rust-Handle **zuerst** frei (damit Rust `drop_fn` bei noch aktiven Upcall-Stubs aufruft) und schließt erst danach die Callback-`Arena`.
- **Fallstricke**: Übergeben Sie `--enable-native-access=ALL-UNNAMED` ab JDK 23+; schließen Sie niemals eine geteilte Callback-`Arena`, bevor das zugehörige native Handle geschlossen wurde.

@tab [android] Android AAR
**Transport**: Kompakte C99-JNI-Brücke (`jvm/synop-jni`, `jvm/synop-android`, **74 / 74** JNI-Paritätsmethoden) für Android ART Java 17 (ohne Panama FFM). Nutzt Zero-Copy-`ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())` (`GetDirectBufferAddress`) sowie `JavaVM` + `GlobalRef` für `SyncVecEnv`-Callbacks.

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

- **Fallstricke**: Heap-gestützte `ByteBuffer.allocate(...)` scheitern bei der Direktadress-Abfrage — nutzen Sie immer `allocateDirect(...)`; übergeben Sie `--arm64-only` an `pack_android_aar.sh` für schnellere Geräte-Iteration und schließen Sie `SyncVecEnv` in `Activity.onDestroy`.

@tab [kmp] KMP / iOS
**Transport**: `jvm/synop-kmp` `commonMain` `expect`/`actual` auf Basis von `jvmMain` (`:synop-java` Panama FFM), `androidMain` (`:synop-jni` + reine Kotlin-`SynopTranslateKmp`-Layout-/Äquivalenzkernel) und `iosMain` (`libsynop_ffi.a` + alle 18 ISO-C99-Header `cpp/include/synop/synop_c*.h` via Kotlin/Native `cinterop`).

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

- **Fallstricke**: `xcodebuild -create-xcframework` läuft nur unter macOS (Linux-CI kompiliert `jvmMain` und `androidMain` mit `kotlinc -Werror`); verpacken Sie Kotlin-Objekte für `iosMain`-C-Callbacks mit `kotlinx.cinterop.StableRef.create(obj)` und geben Sie sie in `drop_fn` wieder frei.
:::

---

## 4. Detailreferenz

:::details Vollständige 6-Sprachen- & 4-Engine-Paritätsmatrix (1.759 Symbole, 179 PODs)
| Sprache / Plattform | Bindungs-Crate / Verzeichnis | ABI / Transport | Symbole / PODs | Live-RL-Trainer | Diagnostik & Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 Crates | Direkte Rust-API | Native 22-Crate-API | 20 / 20 | Vollständig |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | Vollständige 18 Crates + `translate` | 20 / 20 | Vollständig + Jupyter-HTML + AST-Rewriter |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Reines C-Node-API v9 (`napi-rs`) | Vollständige 18 Crates + `Symbol.dispose` | 20 / 20 | Vollständig (22 Translate-N-API-Ops) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | Reines C99 `libsynop_ffi` | **1.759 / 1.759** · **179 / 179** PODs | 20 / 20 | Vollständig (20 Translate-C99-Ops) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT-Split | **1.759 / 1.759** + `USynopVecEnvComponent` | 20 / 20 | Vollständig |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1.759 / 1.759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Vollständig (`SynopTranslationHub`) |
| **Java 23 (Desktop/Server)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1.759 / 1.759** · **179 / 179** `StructLayout` | 20 / 20 | Vollständig (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99-JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI-Parität + AAR | `SyncVecEnv`-Live-Brücke | Kern + KMP-Fallback |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | Einheitliche KMP-API + `SynOPFFI.xcframework` | Einheitliche KMP-API | Vollständig (`SynopTranslateKmp`) |
:::

:::details 4-Schichten-POD-Verifikation & Speicherbesitz-Vertrag
### `SynopStatus`-Codes & Fehlerinspektions-Symbole

Threadlokale Inspektionssymbole: `SynopStatus synop_last_error_code(void)`, `const char* synop_last_error_utf8(size_t* out_len)` (NUL-terminiertes UTF-8, gültig bis zum nächsten Fehler auf demselben Thread) und `void synop_clear_last_error(void)`.

| `SynopStatus`-Konstante | Code | Auslösebedingung | Empfohlene Host-Reaktion |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | Aufruf erfolgreich | Ausgabepuffer / Handles sicher lesen |
| `SYNOP_ERR_NULL_POINTER` | `1` | `NULL` für Pflichtpointer oder nicht-leeren Slice übergeben | Aufrufer-Marshaling / Pufferallokation korrigieren |
| `SYNOP_ERR_INVALID_ARG` | `2` | Ungültige Shape, Rang, Dialektname oder fehlerhaftes JSON | `synop_last_error_utf8` an Nutzer ausgeben |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` oder `+/-Inf` an endlicher Eingangs-/Mathegrenze abgewiesen | Eingaben prüfen oder `MaskSafe`-Eingang verwenden |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | Domänenskalar-Verstoß (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | Hyperparameter vor FFI-Aufruf klemmen/validieren |
| `SYNOP_ERR_COMPUTE` | `5` | Kernel- oder HAL-Ausführungsfehler | `synop_numeric_status_snapshot` & Fehlertext prüfen |
| `SYNOP_ERR_RL` | `6` | Fehler in RL-Trainer, Rollout-Puffer oder Env-Callback | Callback-Rückgabecode & Env-Dimensionen prüfen |
| `SYNOP_ERR_PANIC` | `255` | Rust-Panic an der `PanicFirewall`-Grenze abgefangen | Bug-Report protokollieren; Host-Prozess läuft weiter |

### 4-Schichten-POD-Größenprüfungen (179 Structs)

| Prüfschicht | Exakter Mechanismus | Beispielhafte fixierte POD-Größen |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | `Unsafe.SizeOf<T>()`-Assertions (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (alle 179 PODs) |
| **Java 23 Panama (`jvm/synop-java/`)** | `MemoryLayout.byteSize()`-Assertions | Alle 179 `StructLayout`s gegen C99-Header geprüft |

### Besitzregeln & minimales C99-Beispiel

- **Physische NULL-Abweisung**: Jeder Pointer durchläuft `NonNull::new`; `NULL` liefert `SYNOP_ERR_NULL_POINTER`.
- **Rust-eigene UTF-8-Strings**: Geben Sie jede `char** out_*`-Allokation mit `synop_string_free(char* ptr)` frei — niemals mit Host-`free()`.
- **Opake 8-Byte-Handles**: Geben Sie `SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, Trainer-Handles und Diagnostik-Monitore über gepaartes `*_free` frei (`NULL` ist ein sicherer No-Op).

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

:::details Vollständige Polyglot-CI-Verifikationsbefehle
Führen Sie alle 6 Gates lokal aus, bevor Sie ein Release schneiden oder ein C99-Symbol/POD ändern (setzen Sie `CUDA_VISIBLE_DEVICES=`, solange GPU-Läufe aktiv sind):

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
:::
