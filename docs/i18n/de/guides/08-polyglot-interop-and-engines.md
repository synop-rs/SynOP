# 08 — Polyglot-Native-Interop & Game-/Mobile-Engines

SynOP stellt seinen rein Rust-nativen Kern für Compute, numerische Sicherheit, Diagnostik, RL und den Central-Hub-Transpiler über **6 Host-Sprachen** und **4 Game-/Mobile-Deployment-Plattformen** aus einer einzigen kompilierten nativen Engine bereit — mit **null `Python.h`**, **null V8-C++-Headern**, **null `msvcp140`-Laufzeitabhängigkeit** und **100 % Symbol- & POD-Layout-Parität**.

Dieses Handbuch führt durch die C99-ABI-Firewall im Herzen von SynOP, gefolgt von Schritt-für-Schritt-Anleitungen zu Build, Speicherlebenszyklus, Fehlerbehandlung, Callbacks, Paketierung und Fehlerbehebung für jede unterstützte Sprache und Engine.

---

## 1. Vollständige 6-Sprachen- + 4-Engines-Paritätsmatrix

| Sprache / Plattform | Binding-Crate / Verzeichnis | ABI / Transport | Symbole / PODs | Live-RL-Trainer | Diagnostik & Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 Crates | Direkte Rust-API | Native 22-Crate-API | 20 / 20 | Vollständig |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | Volle 18-Crate + `translate` | 20 / 20 | Vollständig + Jupyter-HTML + AST-Rewriter |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Reines C Node-API v9 (`napi-rs`) | Volle 18-Crate + `Symbol.dispose` | 20 / 20 | Vollständig (22 Translate-N-API-Ops) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | Reines C99 `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** PODs | 20 / 20 | Vollständig (20 Translate-C99-Ops) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + UHT-Split | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | Vollständig |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Vollständig (`SynopTranslationHub`) |
| **Java 23 (Desktop/Server)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | Vollständig (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | C99 JNI + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** JNI-Parität + AAR | `SyncVecEnv`-Live-Brücke | Kern + KMP-Fallback |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | Einheitliche KMP-API + `SynOPFFI.xcframework` | Einheitliche KMP-API | Vollständig (`SynopTranslateKmp`) |

```mermaid
flowchart LR
    CORE["Rein Rust-nativer SynOP-Kern (22 Crates)"] --> PY["PyO3 0.23<br/>Python (.venv / torch)"]
    CORE --> NAPI["Node-API v9<br/>TypeScript (@synop-rs/synop)"]
    CORE --> FFI["Reine C99-ABI-Firewall<br/>libsynop_ffi (cdylib + staticlib)<br/>1,759 Symbole · 179 PODs"]

    FFI --> CPP["C99 & C++20<br/>(-fno-exceptions -fno-rtti)"]
    CPP --> UE5["Unreal Engine 5.3+<br/>SynOP.uplugin"]
    FFI --> CS["C# / .NET 8 & netstandard2.1<br/>Unity UPM (Mono + IL2CPP)"]
    FFI --> JAVA["Java 23 Panama FFM<br/>(jvm/synop-java)"]
    FFI --> JNI["Android ART JNI + AAR<br/>(jvm/synop-jni / synop-android)"]
    FFI --> IOS["iOS XCFramework<br/>(cinterop + libsynop_ffi.a)"]
    JAVA & JNI & IOS --> KMP["Kotlin Multiplatform<br/>(jvm/synop-kmp commonMain)"]
```

---

## 2. Vertiefung in die reine C99-ABI-Firewall (`crates/synop-ffi`)

`libsynop_ffi` (gleichzeitig als `cdylib` und `staticlib` gebaut) ist das einzige native Binary hinter C99, C++20, Unreal Engine 5, C#/.NET, Unity IL2CPP, Java 23 Panama FFM, Android JNI und iOS `cinterop`. Drei unverhandelbare Engineering-Garantien machen es in Game-Engines, JVMs und Mobile-Sandboxes sicher.

### 2.1 `PanicFirewall` & `dlclose`-sicherer TLS-Error-Slot (`crates/synop-ffi/src/firewall.rs`)

Das Abwickeln einer Rust-Panic über `extern "C"` ist sofortiges Undefined Behavior. Jedes einzelne der **1,759** exportierten C-Symbole läuft in `ffi_guard(...)`:

1. **Löschen & Abfangen**: Leert den Fehler-Slot des aufrufenden Threads und führt den FFI-Rumpf dann in `std::panic::catch_unwind(AssertUnwindSafe(...))` aus.
2. **Festbreitiger `SynopStatus` (`uint32_t`)**: Bildet `Ok(())`, Domänenfehler, NULL-Zeiger, nicht-endliche Floats und abgefangene Panics auf deterministische Statuscodes ab:
   - `SYNOP_OK = 0` · `SYNOP_ERR_NULL_POINTER = 1` · `SYNOP_ERR_INVALID_ARG = 2` · `SYNOP_ERR_NON_FINITE = 3` · `SYNOP_ERR_OUT_OF_DOMAIN = 4` · `SYNOP_ERR_COMPUTE = 5` · `SYNOP_ERR_RL = 6` · `SYNOP_ERR_PANIC = 255`.
3. **1032-Byte `dlclose`-sicherer `Copy`-TLS-Puffer**: Fehlerkontext liegt in einem `#[repr(C)]` `Copy`-Struct (`!needs_drop`, zur Kompilierzeit geprüft `size_of::<ErrorSlot>() == 1032`: `code: u32`, `len: u32`, `msg: [u8; 1024]`). Da beim Beenden eines Worker-Threads kein TLS-Destruktor läuft, verursacht das dynamische Entladen von `libsynop_ffi.so` via `dlclose`/`FreeLibrary` (Unreal-Editor-Hot-Reload, Unity-Editor-Domain-Reload) niemals Segfaults.
4. **C99-Symbole zur Fehlerinspektion**:
   - `SynopStatus synop_last_error_code(void)` — liefert den letzten Statuscode des Threads.
   - `const char* synop_last_error_utf8(size_t* out_len)` — liefert einen NUL-terminierten UTF-8-Diagnosezeiger, gültig bis zum nächsten FFI-Fehler auf diesem Thread (High-Level-Bindings bieten dies als `.message` / `ErrorInfo` an).
   - `void synop_clear_last_error(void)` — löscht den Fehler-Slot des aufrufenden Threads.

| `SynopStatus`-Konstante | Code | Auslösebedingung | Empfohlene Host-Reaktion |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | Aufruf erfolgreich | Ausgabepuffer / Handles sicher lesen |
| `SYNOP_ERR_NULL_POINTER` | `1` | `NULL` an einen Pflichtzeiger oder nicht-leeren Slice übergeben | Aufrufer-Marshaling / Pufferallokation korrigieren |
| `SYNOP_ERR_INVALID_ARG` | `2` | Ungültige Shape, Rang, Dialektname oder fehlerhaftes JSON | `synop_last_error_utf8` an den Benutzer durchreichen |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` oder `±Inf` an endlichem Eingang / Rechengrenze abgelehnt | Vorgelagerte Eingaben prüfen oder `MaskSafe`-Eingang nutzen |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | Domänenskalar-Verletzung (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | Hyperparameter vor dem FFI-Aufruf klemmen/validieren |
| `SYNOP_ERR_COMPUTE` | `5` | Kernel- oder HAL-Ausführungsfehler | `synop_numeric_status_snapshot` & Fehlertext auswerten |
| `SYNOP_ERR_RL` | `6` | Fehler in RL-Trainer, Rollout-Puffer oder Env-Callback | Callback-Rückgabecode & Env-Dimensionen prüfen |
| `SYNOP_ERR_PANIC` | `255` | Rust-Panic an der `PanicFirewall`-Grenze abgefangen | Fehlerbericht protokollieren; Host-Prozess bleibt stabil und sicher |

### 2.2 Vierschichtige POD-Layout-Verifikation

Alle **179** `#[repr(C)]`-POD-Structs sind gleichzeitig über vier Sprachen hinweg in ihrer Größe fixiert, sodass jede Feld- oder Alignment-Abweichung zur Kompilier-/Testzeit fehlschlägt:

| Verifikationsschicht | Exakter Mechanismus | Beispiele gesperrter POD-Größen |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | `Unsafe.SizeOf<T>()`-Assertions (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (alle 179 PODs) |
| **Java 23 Panama (`jvm/synop-java/`)** | `MemoryLayout.byteSize()`-Assertions | Alle 179 `StructLayout`s gegen C99-Header verifiziert |

### 2.3 Speichereigentum & deterministischer Freigabevertrag

- **Physische NULL-Ablehnung**: Jeder Zeigerparameter durchläuft `NonNull::new` vor der Dereferenzierung; `NULL` liefert sauber `SYNOP_ERR_NULL_POINTER`.
- **Rust-eigene UTF-8-Strings**: Jeder von Rust allokierte `char** out_*`-String **muss** über `synop_string_free(char* ptr)` freigegeben werden — niemals über das `free()` des Hosts.
- **Opake 8-Byte-Handles**: Jedes opake Handle (`SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, Trainer-Handles, Diagnose-Monitore) wird über seine zugehörige `*_free`-Funktion freigegeben (`NULL` ist ein sicherer No-Op):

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

## 3. Schritt-für-Schritt-Leitfaden je Sprache & Game-/Mobile-Engine

### 3.1 Python (`PyO3 0.23` + `maturin`)

- **Build & Installation**:
  ```bash
  CUDA_VISIBLE_DEVICES= uv run maturin develop --release
  ```
- **GIL-Verwaltung & 33-DType-Interop**: Rechenintensive Rust-Einstiegspunkte geben den Python-GIL frei (`py.allow_threads(...)`), sodass multithreaded Python-Worker über Kerne skalieren. `Tensor.tolist()` und Puffereingang unterstützen alle **33 SynOP-DTypes** (`F32`, `F64`, `F16`, `BF16`, `FP8`, Ganzzahl- und quantisierte Formate) mit strikter Endlichkeitsvalidierung.
- **Abhängigkeitsfreier Kern vs. Live-ML-Integration**:
  - Die abhängigkeitsfreie `.venv` führt **100 % von SynOP** aus — Kern-Compute, Diagnostik, alle 20 RL-Trainer, den kanonischen Hub `synop.translate`, `HubOracle` und `SourceRewriter` — ganz ohne `torch` oder `transformers`.
  - Das Installieren von `torch` und `transformers` schaltet die Live-Paritäts-Gates `verify_pytorch_equivalence` und `verify_huggingface_live` frei.
  ```python
  import synop
  from synop import translate as st

  t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
  assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
  dialects = st.supported_dialects()             # Zero external ML deps required
  ```
- **Speicher- & Fehlerlebenszyklus**: PyO3-`#[pyclass]`-Wrapper koppeln native Rust-`Arc`-/Box-Drops an die Python-Objektfinalisierung; Rust-Fehler werden ohne rohe Segfaults auf typisierte Python-Exceptions (`ValueError`, `RuntimeError`) abgebildet.
- **Häufige Stolperfallen**:
  - Mischen Sie niemals `pip install` in eine `uv`-verwaltete Umgebung; verwenden Sie stets `uv run maturin develop`.
  - Stellen Sie CPU-Testbefehlen `CUDA_VISIBLE_DEVICES=` voran, wenn auf derselben Maschine ein GPU-Trainingslauf aktiv ist.

### 3.2 TypeScript / JavaScript (`@synop-rs/synop`, Node-API v9)

- **Build & Native Staging**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
  SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
  cd ts && npm run build && npm test
  ```
  `ts/scripts/stage-native.mjs` kopiert `target/<profile>/libsynop_node.{so,dylib,dll}` nach `ts/synop_node.node` und kopiert `generated/ts/synop_opschema.ts` nach `ts/src/_opschema_generated.ts`.
- **Zero-Copy-`Float32Array` & TC39 `using` / `Symbol.dispose`**: Numerische APIs akzeptieren und liefern `Float32Array` direkt über Node-API-v9-Typed-Array-Puffer (null Kopplung an V8-C++-Header). Jedes native Handle (`Tensor`, Diagnose-Monitore, RL-Trainer) implementiert `[Symbol.dispose]()` für deterministische Off-Heap-Freigabe:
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
- **Fehlerbehandlung & Typisierung**: Alle `SynopStatus`-Fehler werfen reguläre JS-`Error`-Objekte mit der Rust-Diagnosemeldung; das gesamte Paket besteht striktes `tsc --noEmit`.
- **Häufige Stolperfallen**:
  - Greifen Sie nach Verlassen seines Blocks (oder nach `.dispose()`) nicht mehr auf ein `using`-Handle zu; SynOP schützt vor Use-after-Free und wirft sofort.
  - Übergeben Sie `SYNOP_PROFILE=release` an `stage-native.mjs` für Release-Binaries (Standard ist `debug`).

### 3.3 C99 & C++20 (`cpp/include/synop/`)

- **Build & CMake-Integration**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
  ```
  Einbindung in ein beliebiges CMake-Projekt:
  ```cmake
  target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
  target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
  ```
- **`-fno-exceptions -fno-rtti` RAII, `Expected<T>` & Zero-Byte-`TypedTensor`**:
  - Alle C99-Header bestehen `gcc -std=c99 -Wall -Wextra -Werror -pedantic`; alle C++20-Header bestehen `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`.
  - Jedes Handle (`synop::Tensor`, `synop::translate::OwnedCString`) ist ein 8-Byte Move-only-RAII-Wrapper.
  - Fehlschlagbare Funktionen liefern `synop::Expected<T>` (Wert `T` oder ein festes 288-Byte-`synop::ErrorInfo`, befüllt über `synop_last_error_utf8`).
  - `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` kodiert numerische Sicherheit zur Kompilierzeit mit **0 Byte Laufzeit-Overhead** (`sizeof(TypedTensor<S>) == 8`):
  ```cpp
  #include "synop/tensor.hpp"

  auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
  auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
  if (!logits || !mask) {
      std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
  }
  ```
- **Häufige Stolperfallen**: Lassen Sie niemals C++-Exceptions aus C-Callbacks entweichen, die an `libsynop_ffi` übergeben wurden; markieren Sie Callbacks als `noexcept` und liefern Sie einen `SynopStatus`-Fehlercode zurück.

### 3.4 Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)

- **Makro-Hygiene**: Unreals `CoreMinimal.h` und `Windows.h` definieren 15 berüchtigt invasive Makros (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`). `cpp/tests/ue5_adapter_test.cpp` kompiliert und testet alle 4 UE5-Plugin-Header, nachdem jedes einzelne dieser Makros vor dem Einbinden vordefiniert wurde.
- **Saubere UHT-Trennung (`Source/SynOPRuntime/Public/`)**:
  - `SynopVecEnvBridge.h`: Reines C++20 `synop::unreal::ISynopVecEnvHandler` und `FSynopVecEnvBridge` (kompiliert eigenständig ohne Unreal Header Tool; führt Callbacks synchron auf dem Game-/Simulations-Thread ohne versteckte Threads aus).
  - `SynopVecEnvComponent.h`: Top-Level-`UCLASS()` `USynopVecEnvComponent : public UActorComponent, public synop::unreal::ISynopVecEnvHandler`, direkt einsatzbereit für Blueprint-/C++-Aktoren:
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
- **Paketierung & Installation**:
  ```bash
  # Validates SynOP.uplugin, builds synop-ffi (release), stages C/C++20 headers + synop_abi.h + native libs
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
  # Optional flags: --skip-rust (re-stage existing libs) | --debug (stage target/debug)
  ```
  Das Skript befüllt `unreal/Plugins/SynOP/Source/ThirdParty/SynOPFFI/` (`Include/synop/`, `GeneratedInclude/synop_abi.h`, `Lib/`). Kopieren Sie `unreal/Plugins/SynOP/` nach `<YourUE5Project>/Plugins/SynOP/`, aktivieren Sie `"SynOP"` in Ihrer `.uproject` und generieren Sie die Visual-Studio-/Rider-/Xcode-Projektdateien neu.
- **Häufige Stolperfallen**: Halten Sie `*.generated.h` in UHT-Headern stets als letztes `#include`, und lassen Sie `EndPlay()` vor dem PIE-(Play-In-Editor-)Abbau `Bridge.Shutdown()` aufrufen.

### 3.5 C# / .NET (`netstandard2.1` + `net8.0`) & Unity UPM (`com.synop.runtime`)

- **Dual-Target & IL2CPP-AOT-Linken**:
  - Kompiliert sauber sowohl für `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono & IL2CPP AOT) als auch für `.NET 8.0`.
  - `SynopNativeLib.LibName` wählt unter `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` automatisch `[DllImport("__Internal")]` (linkt `libsynop_ffi.a` statisch in den IL2CPP-Build) und überall sonst `"synop_ffi"`.
- **IL2CPP-sichere Callbacks & Zero-GC-`Span<float>` / `NativeArray<float>`**:
  - Jeder RL-/Diagnose-Callback läuft über statische `[AOT.MonoPInvokeCallback(typeof(...))]`-Trampoline gepaart mit `GCHandle`-Kontext-Pinning (kein Laufzeit-JIT-Emit; `GCHandle.Free()` läuft automatisch in `drop_fn`).
  - Leiten Sie von `SynopVecEnvBehaviour` (`Runtime/Unity/SynopVecEnvBehaviour.cs`) für sofort einsatzbereite Unity-RL-Umgebungen ab, oder nutzen Sie `SynopUnityExtensions` (`#if UNITY_5_3_OR_NEWER`) für Zero-GC-Burst-/Jobs-`NativeArray<float>`-Transfers:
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
- **Paketierung & Installation in Unity**:
  ```bash
  # Checks zero .asmdef same-directory collisions, builds synop-ffi + SynOP.dll, stages into UPM
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
  # Optional flags: --skip-rust | --skip-dotnet | --debug
  ```
  Klicken Sie im Unity Package Manager auf **Add package from disk…** und wählen Sie `unity/Packages/com.synop.runtime/package.json`.
- **Häufige Stolperfallen**: Übergeben Sie unter IL2CPP niemals ein Instanz-Lambda direkt als nativen Funktionszeiger; belassen Sie reine Unity-Skripte in `Runtime/Unity/` (mit `SynOP.Unity.asmdef`), um `.asmdef`-Kollisionen mit `SynOP.dll` zu vermeiden.

### 3.6 Java 23 Panama FFM (`jvm/synop-java`)

- **Build & Test**:
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cd jvm && ./gradlew :synop-java:test
  ```
- **Zero-JNI-Architektur & deterministischer Lebenszyklus**:
  - Bindet alle **1,759** C99-Symbole und **179** `StructLayout`s direkt über `java.lang.foreign.Linker`, `MethodHandle` und `MemorySegment` — ganz ohne C-JNI-Boilerplate.
  - Kurzlebige Aufrufe allokieren in `try (Arena arena = Arena.ofConfined())` und geben Rust-Heap-Strings in `finally`-Blöcken über `synop_string_free` frei.
  - `SyncVecEnv` pinnt `Linker.upcallStub`-Callbacks in einer eigenen `Arena.ofShared()`. Beim `close()` gibt es **zuerst das native Rust-Handle frei** (damit Rust `drop_fn` aufruft, solange die Upcall-Stubs noch gültig sind) und schließt **danach** die Callback-`Arena`:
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
- **Häufige Stolperfallen**: Übergeben Sie ab JDK 23 `--enable-native-access=ALL-UNNAMED`; schließen Sie eine geteilte Callback-`Arena` niemals vor dem zugehörigen nativen Handle.

### 3.7 Android ART JNI & AAR (`jvm/synop-jni`, `jvm/synop-android`)

- **Warum JNI unter Android**: Android ART zielt auf Java 17 und enthält kein JDK-23-Panama-FFM. `jvm/synop-jni` ummantelt `libsynop_ffi.so` mit einer kompakten C99-JNI-Brücke (**74 / 74** Paritätsmethoden):
  - **Zero-Copy-`DirectByteBuffer`**: Nutzt `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())` (`GetDirectBufferAddress`), um Floats ohne Array-Kopien pro Schritt auszutauschen.
  - **Live-`JavaVM`- + `GlobalRef`-`SyncVecEnv`-Brücke**: `SynopJniBridge` heftet ein JNI-`GlobalRef` an Ihren `SynopEnvCallback` (`onReset`, `onStep`) und gibt es sauber frei, sobald das native Umgebungshandle freigegeben wird:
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
- **Paketierung des Android-AAR**:
  ```bash
  # Prerequisites: ANDROID_NDK_HOME set, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
  ./scripts/pack_android_aar.sh                 # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
  cd jvm && ./gradlew :synop-android:assembleRelease
  ```
- **Häufige Stolperfallen**: Heap-gestütztes `ByteBuffer.allocate(...)` schlägt bei der Extraktion der direkten Adresse fehl — nutzen Sie stets `allocateDirect(...)`; übergeben Sie `--arm64-only` an `pack_android_aar.sh` für schnellere Geräte-Builds und schließen Sie `SyncVecEnv` in `Activity.onDestroy`.

### 3.8 Kotlin Multiplatform & iOS (`jvm/synop-kmp`, `ios/`)

- **`commonMain`-`expect`-/`actual`-Architektur**:
  `jvm/synop-kmp/src/commonMain/kotlin/rs/synop/kmp/` deklariert eine gemeinsame Kotlin-API (`SynopTranslateKmp`, Tensoren, Diagnostik, RL), implementiert durch drei Plattform-Actuals:
  - `jvmMain` → delegiert an `:synop-java` (Java 23 Panama FFM).
  - `androidMain` → delegiert an `:synop-jni` + reine Kotlin-Layout-/Äquivalenzkernel für `SynopTranslateKmp`.
  - `iosMain` → bindet `libsynop_ffi.a` + alle 18 ISO-C99-Header (`cpp/include/synop/synop_c*.h`) direkt über Kotlin/Native `cinterop`.
  ```kotlin
  // Shared commonMain code — compiles identically for JVM, Android, and iOS
  val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
  val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
  ```
- **Paketierung von `SynOPFFI.xcframework` (macOS + Xcode erforderlich)**:
  ```bash
  # Prerequisites: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
  ./scripts/pack_ios_xcframework.sh
  # Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
  ```
- **Häufige Stolperfallen**: `xcodebuild -create-xcframework` läuft ausschließlich auf macOS (Linux-CI kompiliert und prüft `jvmMain` sowie `androidMain` mit `kotlinc -Werror`); kapseln Sie Kotlin-Objekte, die in `iosMain`-C-Callbacks gereicht werden, in `kotlinx.cinterop.StableRef.create(obj)` und geben Sie sie in `drop_fn` wieder frei.

---

## 4. SSOT-6-Sprachen-Operator-Schema-Codegen (`synop-xtask`)

Alle 6 Host-Sprachen bleiben über `crates/synop-xtask` an eine einzige Single Source of Truth — `synop-opschema::CORE_OP_TABLE` und `SCHEMA_ABI_VERSION` — gekoppelt. Bearbeiten Sie Dateien unter `generated/` niemals manuell.

### Schritt-für-Schritt-Workflow zum Hinzufügen eines neuen Operators

1. **Operator einmalig registrieren** in `crates/synop-opschema/` (`CORE_OP_TABLE`); erhöhen Sie `SCHEMA_ABI_VERSION`, falls sich das Wire-Layout ändert.
2. **Den 6-Sprachen-Generator ausführen**:
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
   ```
   Dadurch werden alle 6 Sprachschema-Artefakte atomar neu erzeugt:
   - `generated/include/synop_abi.h` — C99, C++20, Unreal Engine 5, iOS `cinterop`
   - `generated/python/synop_opschema.py` — Python
   - `generated/ts/synop_opschema.ts` — TypeScript (von `stage-native.mjs` nach `ts/src/_opschema_generated.ts` synchronisiert)
   - `generated/csharp/SynopOpSchema.g.cs` — C# / .NET / Unity UPM
   - `generated/java/SynopOpSchema.java` — Java 23 / Android JNI
   - `generated/kotlin/SynopOpSchema.kt` — Kotlin Multiplatform
3. **Gestagte Engine-Pakete aktualisieren**: Führen Sie bei Bedarf `node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh` und `./scripts/pack_unity_upm.sh` aus.
4. **Null-Drift verifizieren (CI-Gate)**:
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
   ```
   Weicht irgendeine generierte Schemadatei von `CORE_OP_TABLE` ab, beendet sich `--check` sofort mit einem Exit-Code ungleich null, noch bevor nachgelagerte Sprachtestsuiten anlaufen.

---

## 5. End-to-End-Polyglot-Verifikations-Checkliste

Führen Sie vor einem Release oder jeder Änderung an einem C99-Symbol/POD die vollständige Polyglot-Verifikationssuite lokal aus (und halten Sie `CUDA_VISIBLE_DEVICES=` gesetzt, solange GPU-Läufe aktiv sind):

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

Jede Schicht validiert exakt denselben kompilierten Rust-Kern — bestehen also alle sechs Gates, verfügen Sie über lückenlose ABI-, Layout-, Speichersicherheits- und Numerik-Parität über Desktop, Server, Web, Unreal Engine 5, Unity, Android und iOS hinweg.
