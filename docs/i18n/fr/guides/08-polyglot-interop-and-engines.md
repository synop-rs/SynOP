# 08 — Interop native polyglotte & moteurs de jeu / mobile

:::tldr
- **Objectif** | Exécuter le calcul pure-Rust de SynOP, sa sûreté, ses diagnostics, ses 20 entraîneurs RL et son transpileur depuis 6 langages hôtes et 4 moteurs de jeu/mobile à partir d'un seul cœur natif compilé.
- **Ordre** | Comprendre le pare-feu ABI C99 -> suivre la boucle codegen SSOT `synop-xtask` -> appliquer le guide de votre langage ou moteur -> exécuter la suite CI polyglotte à 6 portes.
- **Garantie** | Zéro `Python.h`, zéro en-tête C++ V8, zéro `msvcp140`, 1 759 symboles C99, 179 PODs à taille verrouillée et un `PanicFirewall` TLS de 1032 o sûr sous `dlclose`.
:::

## 1. Topologie des ponts & pare-feu ABI

Un unique cœur Rust de 22 crates se déploie via trois ponts natifs (`PyO3 0.23`, `Node-API v9` et `libsynop_ffi` compilée en `cdylib` et `staticlib`) vers chaque runtime desktop, serveur, jeu et mobile pris en charge.

```mermaid
flowchart TD
    CORE["Cœur SynOP pure-Rust<br/>22 crates · Zéro dépendance externe"]:::copper

    subgraph BRIDGES["Ponts natifs (Zéro Python.h / En-têtes V8)"]
        PYB["PyO3 0.23<br/>Extension Python"]
        NAPIB["Node-API v9<br/>libsynop_node"]
        FFIB["libsynop_ffi (ABI C99)<br/>1 759 symboles · 179 PODs"]:::safe
    end

    subgraph HOSTS["6 langages hôtes"]
        PY["Python 3.10+<br/>33 DTypes · Zéro-Dep"]
        TS["TypeScript / Node 20<br/>Float32Array · using"]
        CPP["C99 &amp; C++20<br/>-fno-exceptions -fno-rtti"]
        CS["C# / .NET 8<br/>netstandard2.1 · P/Invoke"]
        JVM["Java 23 &amp; Kotlin (KMP)<br/>Panama · JNI · cinterop"]
    end

    subgraph ENGINES["4 moteurs jeu &amp; mobile"]
        UE5["Unreal Engine 5.3+<br/>SynOP.uplugin · Split UHT"]
        UNITY["Unity 2022.3+ UPM<br/>Mono + IL2CPP __Internal"]
        ANDROID["Android ART AAR<br/>74 ops JNI · DirectBuf"]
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

Chaque point d'entrée C99 dans `crates/synop-ffi` applique trois contrats ABI stricts afin que les éditeurs de jeux, JVM et bacs à sable mobiles ne plantent jamais à la frontière native.

:::cards
@card [ZÉRO-PANIQUE] `PanicFirewall` (`firewall.rs`)
Les 1 759 symboles C99 s'exécutent dans `ffi_guard(...)` (`std::panic::catch_unwind(AssertUnwindSafe(...))`), traduisant chaque erreur ou panique en `SynopStatus` de largeur fixe (`uint32_t` : `0..6` ou `255`).

@card [SÛR DLCLOSE] `ErrorSlot` TLS 1032 o `!needs_drop`
Les détails d'erreur résident dans une structure `#[repr(C)]` `Copy` (`code: u32`, `len: u32`, `msg: [u8; 1024]`) sans destructeur TLS — sûre pour le rechargement à chaud UE5 et le rechargement de domaine Unity Editor via `dlclose`/`FreeLibrary`.

@card [VERROU 4 COUCHES] 179 PODs vérifiés en taille
Chaque POD `#[repr(C)]` est vérifié simultanément en Rust (`size_of`), C99/C++20 (`SYNOP_STATIC_ASSERT`), C# (`Unsafe.SizeOf`) et Java 23 Panama (`MemoryLayout.byteSize`).
:::

---

## 2. Séquence d'appel & nettoyage FFI

Chaque appel C99 réinitialise l'état d'erreur thread-local, intercepte les paniques avant de franchir `extern "C"` et repose sur des libérations appariées déterministes (`synop_string_free` / `*_free`).

```mermaid
sequenceDiagram
    autonumber
    participant Host as Runtime hôte
    participant Firewall as PanicFirewall
    participant Core as Cœur Rust
    participant TLS as ErrorSlot TLS

    Host->>Firewall: Appeler symbole C99 (libsynop_ffi)
    Firewall->>TLS: Vider slot Copy 1032 o (!needs_drop)
    Firewall->>Core: Contrôle NonNull + catch_unwind
    Core-->>Firewall: Ok(résultat) ou Err / panique interceptée
    Firewall->>TLS: Si erreur : stocker SynopStatus + msg UTF-8
    Firewall-->>Host: Retourner SynopStatus (0..6 ou 255)
    Host->>TLS: synop_last_error_utf8(&len) si != SYNOP_OK
    Host->>Firewall: synop_string_free / *_free (nettoyage)
```

### Ajouter un nouvel opérateur via le codegen SSOT `synop-xtask`

Les 6 langages hôtes restent verrouillés sur `synop-opschema::CORE_OP_TABLE` et `SCHEMA_ABI_VERSION`. Ne modifiez jamais manuellement les fichiers sous `generated/`.

:::steps
#### 1. Éditer `synop-opschema`
Enregistrez l'opérateur une seule fois dans `crates/synop-opschema/` (`CORE_OP_TABLE`) et incrémentez `SCHEMA_ABI_VERSION` si le format binaire change.

#### 2. Exécuter `synop-xtask codegen`
Régénérez atomiquement les 6 artefacts de schéma multilingues :
- `generated/include/synop_abi.h` (C99, C++20, UE5, iOS `cinterop`)
- `generated/python/synop_opschema.py` (Python)
- `generated/ts/synop_opschema.ts` (TypeScript, synchronisé vers `ts/src/_opschema_generated.ts`)
- `generated/csharp/SynopOpSchema.g.cs` (C# / .NET / Unity UPM)
- `generated/java/SynopOpSchema.java` (Java 23 / Android JNI)
- `generated/kotlin/SynopOpSchema.kt` (Kotlin Multiplatform)

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
```

#### 3. Déployer les packages moteurs et vérifier `--check`
Synchronisez les bindings (`node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh`, `./scripts/pack_unity_upm.sh`) puis exécutez la porte CI zéro-dérive :

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

#### 4. Exécuter la suite de parité 6 langages
Lancez Rust `synop-ffi`/`synop-translate`, CTest (`-pedantic` + `-fno-exceptions -fno-rtti`), Python `pytest`, Node 20 `npm test`, `dotnet test` et Gradle `:synop-java:test` + `:synop-kmp` (commandes dans la Référence approfondie).
:::

---

## 3. Guides d'intégration par langage & moteur

Choisissez votre runtime cible ci-dessous pour les commandes de build, cycles de vie mémoire/erreurs, extraits prêts à copier et pièges spécifiques.

:::tabs group=lang
@tab [py] Python
**Transport** : `PyO3 0.23` + `maturin` (`src/python/`, `python/synop/`). Les noyaux lourds libèrent le GIL (`py.allow_threads(...)`), `Tensor.tolist()` supporte les **33 DTypes SynOP** et `.venv` exécute 100 % de SynOP sans dépendance ML externe (installer `torch` + `transformers` active `verify_pytorch_equivalence` et `verify_huggingface_live` en direct).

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

- **Cycle de vie & erreurs** : `#[pyclass]` lie les `Drop` Rust à la finalisation Python ; les erreurs Rust deviennent `ValueError` / `RuntimeError`.
- **Points d'attention** : Ne mélangez jamais `pip install` dans un `.venv` géré par `uv` ; préfixez les tests CPU par `CUDA_VISIBLE_DEVICES=` lorsqu'un run GPU tourne.

@tab [ts] TypeScript
**Transport** : Node-API v9 C pur (`crates/synop-node`, `@synop-rs/synop`, zéro en-tête C++ V8). Accepte et renvoie des tampons `Float32Array` zéro-copie et implémente TC39 `using` / `[Symbol.dispose]()` sur toutes les poignées.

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

- **Cycle de vie & erreurs** : `stage-native.mjs` copie `target/<profile>/libsynop_node.{so,dylib,dll}` vers `ts/synop_node.node` et synchronise `generated/ts/synop_opschema.ts` -> `ts/src/_opschema_generated.ts`. Les échecs `SynopStatus` lèvent une `Error` JS ; le package passe `tsc --noEmit` strict.
- **Points d'attention** : Utiliser une poignée `using` déjà libérée lève immédiatement une erreur ; définissez `SYNOP_PROFILE=release` pour les binaires release (`debug` par défaut).

@tab [cpp] C99 / C++20
**Transport** : `libsynop_ffi` C99 pure + C++20 header-only (`cpp/include/synop/`). Valide `gcc -std=c99 -Wall -Wextra -Werror -pedantic` et `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`.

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

- **Cycle de vie & erreurs** : Poignées RAII move-only de 8 octets (`synop::Tensor`, `synop::translate::OwnedCString`), `synop::Expected<T>` transportant une `synop::ErrorInfo` fixe de 288 o et `TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` 0 octet à la compilation (`sizeof == 8`).
- **Points d'attention** : Marquez les callbacks C natifs `noexcept` et renvoyez un code `SynopStatus` — ne laissez jamais une exception C++ se propager à travers `libsynop_ffi`.

@tab [ue5] Unreal Engine 5
**Transport** : `unreal/Plugins/SynOP/` (UE 5.3+, C++20 `-fno-exceptions -fno-rtti`). Les 4 en-têtes du plugin passent `cpp/tests/ue5_adapter_test.cpp` avec les 15 macros invasives Unreal/Windows prédéfinies (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`).

```bash
# Validates SynOP.uplugin, builds synop-ffi (release), stages headers + synop_abi.h + native libs
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
# Optional flags: --skip-rust | --debug
```

**Séparation UHT propre** : `SynopVecEnvBridge.h` fournit `ISynopVecEnvHandler` / `FSynopVecEnvBridge` en C++20 pur (synchrone sur le game thread, zéro thread caché) ; `SynopVecEnvComponent.h` l'encapsule dans une `UCLASS()` instanciable en Blueprint.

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

- **Installation** : Copiez `unreal/Plugins/SynOP/` (peuplé sous `Source/ThirdParty/SynOPFFI/{Include/synop,GeneratedInclude/synop_abi.h,Lib}`) dans `<Project>/Plugins/SynOP/`, activez `"SynOP"` dans `.uproject` et régénérez les fichiers projet.
- **Points d'attention** : Gardez `*.generated.h` en dernier `#include` ; appelez `Bridge.Shutdown()` dans `EndPlay()` avant la fermeture PIE.

@tab [cs] C# / Unity
**Transport** : P/Invoke ciblant `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono & IL2CPP AOT) et `net8.0` (`csharp/`, `unity/Packages/com.synop.runtime/`). `SynopNativeLib.LibName` bascule sur `[DllImport("__Internal")]` sous `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` (`libsynop_ffi.a` statique) et `"synop_ffi"` partout ailleurs.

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

- **Installation & callbacks** : Ajoutez `unity/Packages/com.synop.runtime/package.json` via Unity Package Manager (**Add package from disk...**). Les trampolines statiques `[AOT.MonoPInvokeCallback(typeof(...))]` épinglent le contexte par `GCHandle` (libéré dans `drop_fn`).
- **Points d'attention** : Ne passez jamais de lambdas d'instance comme pointeurs de fonction natifs sous IL2CPP ; placez les scripts Unity dans `Runtime/Unity/` (`SynOP.Unity.asmdef`) pour éviter toute collision `.asmdef` avec `SynOP.dll`.

@tab [java] Java 23 FFM
**Transport** : JDK 23 Panama FFM (`jvm/synop-java`) liant directement les **1 759** symboles C99 et **179** `StructLayout` via `java.lang.foreign.Linker`, `MethodHandle` et `MemorySegment` — zéro code C JNI.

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

- **Cycle de vie** : `SyncVecEnv.close()` libère d'abord la poignée Rust native (afin que Rust invoque `drop_fn` tant que les stubs upcall restent actifs), puis ferme l'`Arena` des callbacks.
- **Points d'attention** : Passez `--enable-native-access=ALL-UNNAMED` sous JDK 23+ ; ne fermez jamais une `Arena` partagée avant la poignée native propriétaire.

@tab [android] Android AAR
**Transport** : Pont JNI C99 compact (`jvm/synop-jni`, `jvm/synop-android`, **74 / 74** méthodes de parité JNI) pour Android ART Java 17 (sans Panama FFM). Utilise `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())` zéro-copie (`GetDirectBufferAddress`) ainsi que `JavaVM` + `GlobalRef` pour les callbacks `SyncVecEnv`.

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

- **Points d'attention** : `ByteBuffer.allocate(...)` sur le tas échoue à l'extraction d'adresse directe — utilisez toujours `allocateDirect(...)` ; passez `--arm64-only` à `pack_android_aar.sh` pour itérer plus vite sur appareil, et fermez `SyncVecEnv` dans `Activity.onDestroy`.

@tab [kmp] KMP / iOS
**Transport** : `commonMain` `expect`/`actual` de `jvm/synop-kmp` appuyé sur `jvmMain` (`:synop-java` Panama FFM), `androidMain` (`:synop-jni` + noyaux layout/équivalence Kotlin purs `SynopTranslateKmp`) et `iosMain` (`libsynop_ffi.a` + les 18 en-têtes ISO C99 `cpp/include/synop/synop_c*.h` via Kotlin/Native `cinterop`).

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

- **Points d'attention** : `xcodebuild -create-xcframework` ne tourne que sur macOS (la CI Linux compile `jvmMain` et `androidMain` avec `kotlinc -Werror`) ; encapsulez les objets Kotlin passés aux callbacks C `iosMain` dans `kotlinx.cinterop.StableRef.create(obj)` et libérez-les dans `drop_fn`.
:::

---

## 4. Référence approfondie

:::details Matrice complète de parité 6 langages & 4 moteurs (1 759 symboles, 179 PODs)
| Langage / plateforme | Crate / dossier binding | ABI / transport | Symboles / PODs | Entraîneurs RL actifs | Diagnostics & Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 crates | API Rust directe | API native 22 crates | 20 / 20 | Complet |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | Complet 18 crates + `translate` | 20 / 20 | Complet + HTML Jupyter + Réécrivain AST |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Node-API v9 C pur (`napi-rs`) | Complet 18 crates + `Symbol.dispose` | 20 / 20 | Complet (22 ops Translate N-API) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | `libsynop_ffi` C99 pure | **1 759 / 1 759** · **179 / 179** PODs | 20 / 20 | Complet (20 ops Translate C99) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + split UHT | **1 759 / 1 759** + `USynopVecEnvComponent` | 20 / 20 | Complet |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1 759 / 1 759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Complet (`SynopTranslationHub`) |
| **Java 23 (Desktop/Serveur)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1 759 / 1 759** · **179 / 179** `StructLayout` | 20 / 20 | Complet (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | JNI C99 + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** parité JNI + AAR | Pont `SyncVecEnv` live | Cœur + repli KMP |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | API KMP unifiée + `SynOPFFI.xcframework` | API KMP unifiée | Complet (`SynopTranslateKmp`) |
:::

:::details Vérification POD 4 couches & contrat de propriété mémoire
### Codes `SynopStatus` & symboles d'inspection d'erreur

Symboles d'inspection thread-local : `SynopStatus synop_last_error_code(void)`, `const char* synop_last_error_utf8(size_t* out_len)` (UTF-8 terminé par NUL valide jusqu'à l'erreur suivante sur ce thread) et `void synop_clear_last_error(void)`.

| Constante `SynopStatus` | Code | Condition de déclenchement | Action hôte recommandée |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | Appel réussi | Lire les tampons / poignées de sortie en toute sûreté |
| `SYNOP_ERR_NULL_POINTER` | `1` | `NULL` passé à un pointeur requis ou une tranche non vide | Corriger le marshaling ou l'allocation du tampon appelant |
| `SYNOP_ERR_INVALID_ARG` | `2` | Forme, rang, nom de dialecte ou JSON invalide | Remonter `synop_last_error_utf8` à l'utilisateur |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` ou `+/-Inf` rejeté à l'entrée finie / frontière math | Inspecter les entrées amont ou utiliser l'entrée `MaskSafe` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | Violation de scalaire de domaine (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | Borner/valider l'hyperparamètre avant l'appel FFI |
| `SYNOP_ERR_COMPUTE` | `5` | Erreur d'exécution noyau ou HAL | Consulter `synop_numeric_status_snapshot` & le texte d'erreur |
| `SYNOP_ERR_RL` | `6` | Échec entraîneur RL, tampon rollout ou callback env | Vérifier le code de retour du callback & les dimensions env |
| `SYNOP_ERR_PANIC` | `255` | Panique Rust interceptée à la frontière `PanicFirewall` | Journaliser le bug ; le processus hôte reste vivant |

### Verrous de taille POD sur 4 couches (179 structures)

| Couche de vérification | Mécanisme exact | Exemples de tailles POD verrouillées |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12 o` · `ErrorSlot` = `1032 o` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32 o` · `SynopGrpoLossResult` = `40 o` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | Assertions `Unsafe.SizeOf<T>()` (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48 o` (les 179 PODs) |
| **Java 23 Panama (`jvm/synop-java/`)** | Assertions `MemoryLayout.byteSize()` | Les 179 `StructLayout` vérifiés face aux en-têtes C99 |

### Règles de propriété & exemple C99 minimal

- **Rejet physique du NULL** : Chaque pointeur passe par `NonNull::new` ; `NULL` renvoie `SYNOP_ERR_NULL_POINTER`.
- **Chaînes UTF-8 détenues par Rust** : Libérez chaque allocation `char** out_*` avec `synop_string_free(char* ptr)` — jamais avec le `free()` hôte.
- **Poignées opaques 8 octets** : Libérez `SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, poignées d'entraîneur et moniteurs diagnostics via leur `*_free` apparié (`NULL` est un no-op sûr).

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

:::details Commandes complètes de vérification CI polyglotte
Exécutez les 6 portes localement avant toute release ou modification de symbole/POD C99 (gardez `CUDA_VISIBLE_DEVICES=` défini tant qu'un run GPU est actif) :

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
