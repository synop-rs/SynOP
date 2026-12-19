# 08 — Interopérabilité native polyglotte et moteurs de jeu / mobile

SynOP expose son cœur en Rust pur de calcul, de sûreté numérique, de diagnostics, de RL et de transpileur central hub à travers **6 langages hôtes** et **4 plateformes de déploiement jeu/mobile** à partir d'un unique moteur natif compilé — avec **zéro `Python.h`**, **zéro en-tête C++ V8**, **zéro dépendance d'exécution `msvcp140`** et **100 % de parité de symboles et de dispositions POD**.

Ce manuel détaille le pare-feu ABI C99 au cœur de SynOP, suivi des instructions étape par étape de compilation, cycle de vie mémoire, gestion d'erreurs, callbacks, empaquetage et dépannage pour chaque langage et moteur pris en charge.

---

## 1. Matrice complète de parité 6 langages + 4 moteurs

| Langage / Plateforme | Crate / Répertoire de liaison | ABI / Transport | Symboles / POD | Entraîneurs RL actifs | Diagnostics et Translate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Rust** | `synop` + 21 crates | API Rust directe | API native 22 crates | 20 / 20 | Complet |
| **Python** | `src/python/` + `python/synop/` | `PyO3 0.23` + `maturin` | 18 crates complets + `translate` | 20 / 20 | Complet + HTML Jupyter + Réécrivain AST |
| **TypeScript / JS** | `crates/synop-node` + `ts/` | Node-API v9 en C pur (`napi-rs`) | 18 crates complets + `Symbol.dispose` | 20 / 20 | Complet (22 ops N-API Translate) |
| **C99 & C++20** | `crates/synop-ffi` + `cpp/` | C99 pur `libsynop_ffi` | **1,759 / 1,759** · **179 / 179** POD | 20 / 20 | Complet (20 ops C99 Translate) |
| **Unreal Engine 5.3+** | `unreal/Plugins/SynOP/` | C++20 `-fno-exceptions -fno-rtti` + séparation UHT | **1,759 / 1,759** + `USynopVecEnvComponent` | 20 / 20 | Complet |
| **C# / .NET / Unity** | `csharp/` + `unity/Packages/com.synop.runtime/` | P/Invoke (`netstandard2.1` + `net8.0`, IL2CPP `__Internal`) | **1,759 / 1,759** · **179 / 179** `Unsafe.SizeOf` | 20 / 20 | Complet (`SynopTranslationHub`) |
| **Java 23 (Bureau/Serveur)** | `jvm/synop-java` | JDK 23 Panama FFM (`MethodHandle` + `Linker.upcallStub`) | **1,759 / 1,759** · **179 / 179** `StructLayout` | 20 / 20 | Complet (`SynopTranslate`) |
| **Android (Java 17 / Kotlin)** | `jvm/synop-jni` + `jvm/synop-android` | JNI C99 + `DirectByteBuffer` + `JavaVM` `GlobalRef` | **74 / 74** parité JNI + AAR | Pont actif `SyncVecEnv` | Cœur + repli KMP |
| **Kotlin Multiplatform & iOS** | `jvm/synop-kmp` + `ios/` | KMP `commonMain`/`jvmMain`/`androidMain`/`iosMain` + `cinterop` | API KMP unifiée + `SynOPFFI.xcframework` | API KMP unifiée | Complet (`SynopTranslateKmp`) |

```mermaid
flowchart LR
    CORE["Cœur SynOP en Rust pur (22 Crates)"] --> PY["PyO3 0.23<br/>Python (.venv / torch)"]
    CORE --> NAPI["Node-API v9<br/>TypeScript (@synop-rs/synop)"]
    CORE --> FFI["Pare-feu ABI C99 pur<br/>libsynop_ffi (cdylib + staticlib)<br/>1,759 symboles · 179 POD"]

    FFI --> CPP["C99 & C++20<br/>(-fno-exceptions -fno-rtti)"]
    CPP --> UE5["Unreal Engine 5.3+<br/>SynOP.uplugin"]
    FFI --> CS["C# / .NET 8 & netstandard2.1<br/>Unity UPM (Mono + IL2CPP)"]
    FFI --> JAVA["Java 23 Panama FFM<br/>(jvm/synop-java)"]
    FFI --> JNI["Android ART JNI + AAR<br/>(jvm/synop-jni / synop-android)"]
    FFI --> IOS["iOS XCFramework<br/>(cinterop + libsynop_ffi.a)"]
    JAVA & JNI & IOS --> KMP["Kotlin Multiplatform<br/>(jvm/synop-kmp commonMain)"]
```

---

## 2. Plongée dans le pare-feu ABI C99 pur (`crates/synop-ffi`)

`libsynop_ffi` (compilé simultanément en `cdylib` et `staticlib`) est l'unique binaire natif qui alimente C99, C++20, Unreal Engine 5, C#/.NET, Unity IL2CPP, Java 23 Panama FFM, Android JNI et iOS `cinterop`. Trois garanties d'ingénierie non négociables le rendent sûr à l'intérieur des moteurs de jeu, des JVM et des bacs à sable mobiles.

### 2.1 `PanicFirewall` et emplacement d'erreur TLS sûr pour `dlclose` (`crates/synop-ffi/src/firewall.rs`)

Dérouler une panique Rust à travers `extern "C"` constitue immédiatement un comportement indéfini (UB). Chacun des **1,759** symboles C exportés s'exécute à l'intérieur de `ffi_guard(...)` :

1. **Effacer et piéger** : Efface l'emplacement d'erreur du thread appelant, puis exécute le corps FFI dans `std::panic::catch_unwind(AssertUnwindSafe(...))`.
2. **`SynopStatus` de largeur fixe (`uint32_t`)** : Traduit `Ok(())`, les erreurs de domaine, les pointeurs NULL, les flottants non finis et les paniques piégées en codes de statut déterministes :
   - `SYNOP_OK = 0` · `SYNOP_ERR_NULL_POINTER = 1` · `SYNOP_ERR_INVALID_ARG = 2` · `SYNOP_ERR_NON_FINITE = 3` · `SYNOP_ERR_OUT_OF_DOMAIN = 4` · `SYNOP_ERR_COMPUTE = 5` · `SYNOP_ERR_RL = 6` · `SYNOP_ERR_PANIC = 255`.
3. **Tampon TLS `Copy` de 1032 octets sûr pour `dlclose`** : Le contexte d'erreur réside dans une structure `#[repr(C)]` `Copy` (`!needs_drop`, taille vérifiée à la compilation `size_of::<ErrorSlot>() == 1032` : `code: u32`, `len: u32`, `msg: [u8; 1024]`). Comme aucun destructeur TLS ne s'exécute à la sortie d'un thread worker, le déchargement dynamique de `libsynop_ffi.so` via `dlclose`/`FreeLibrary` (rechargement à chaud dans Unreal Editor, rechargement de domaine dans Unity Editor) ne provoque jamais d'erreur de segmentation.
4. **Symboles C99 d'inspection d'erreur** :
   - `SynopStatus synop_last_error_code(void)` — renvoie le dernier code de statut du thread.
   - `const char* synop_last_error_utf8(size_t* out_len)` — renvoie un pointeur vers un message de diagnostic UTF-8 terminé par NUL, valide jusqu'à la prochaine erreur FFI sur ce thread (les liaisons haut niveau l'exposent sous `.message` / `ErrorInfo`).
   - `void synop_clear_last_error(void)` — efface l'emplacement d'erreur du thread appelant.

| Constante `SynopStatus` | Code | Condition de déclenchement | Action hôte recommandée |
| :--- | :-: | :--- | :--- |
| `SYNOP_OK` | `0` | L'appel a réussi | Lire en toute sécurité les tampons de sortie / handles |
| `SYNOP_ERR_NULL_POINTER` | `1` | `NULL` passé à un pointeur requis ou à une tranche non vide | Corriger le marshaling appelant / l'allocation du tampon |
| `SYNOP_ERR_INVALID_ARG` | `2` | Forme, rang, nom de dialecte invalide ou JSON mal formé | Remonter `synop_last_error_utf8` à l'utilisateur |
| `SYNOP_ERR_NON_FINITE` | `3` | `NaN` ou `±Inf` rejeté à l'entrée finie / frontière mathématique | Inspecter les entrées en amont ou utiliser une entrée `MaskSafe` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | Violation scalaire de domaine (`PositiveF32`, `UnitIntervalF32`, `LogProbF32`) | Borner/valider l'hyperparamètre avant l'appel FFI |
| `SYNOP_ERR_COMPUTE` | `5` | Erreur d'exécution de noyau ou HAL | Inspecter `synop_numeric_status_snapshot` et le texte d'erreur |
| `SYNOP_ERR_RL` | `6` | Échec d'entraîneur RL, tampon de rollout ou callback d'environnement | Vérifier le code retour du callback et les dimensions d'environnement |
| `SYNOP_ERR_PANIC` | `255` | Panique Rust piégée à la frontière `PanicFirewall` | Journaliser un rapport de bogue ; le processus hôte reste vivant et sûr |

### 2.2 Vérification de disposition POD en quatre couches

Toutes les **179** structures POD `#[repr(C)]` ont leur taille verrouillée simultanément dans quatre langages afin que toute dérive de champ ou d'alignement échoue dès la compilation ou les tests :

| Couche de vérification | Mécanisme exact | Exemples de tailles POD verrouillées |
| :--- | :--- | :--- |
| **Rust (`crates/synop-ffi`)** | `const _: () = assert!(core::mem::size_of::<T>() == N);` | `SynopNumericStatusInfo` = `12B` · `ErrorSlot` = `1032B` |
| **C99 / C++20 (`cpp/include/synop/`)** | `SYNOP_STATIC_ASSERT(sizeof(T) == N, ...)` | `SynopHubCertSummary` = `32B` · `SynopGrpoLossResult` = `40B` |
| **C# / Unity (`csharp/SynOP.Tests/`)** | Assertions `Unsafe.SizeOf<T>()` (`netstandard2.1` + `net8.0`) | `SynopEquivalenceReport` = `48B` (l'ensemble des 179 POD) |
| **Java 23 Panama (`jvm/synop-java/`)** | Assertions `MemoryLayout.byteSize()` | L'ensemble des 179 `StructLayout` vérifiés contre les en-têtes C99 |

### 2.3 Contrat de propriété mémoire et de nettoyage déterministe

- **Rejet physique de NULL** : Chaque paramètre pointeur passe par `NonNull::new` avant déréférencement ; `NULL` renvoie proprement `SYNOP_ERR_NULL_POINTER`.
- **Chaînes UTF-8 détenues par Rust** : Chaque chaîne `char** out_*` allouée par Rust **doit** être libérée via `synop_string_free(char* ptr)` — jamais via le `free()` hôte.
- **Handles opaques de 8 octets** : Chaque handle opaque (`SynopTensorHandle*`, `SynopSyncVecEnvHandle*`, handles d'entraîneurs, moniteurs de diagnostics) est libéré par sa fonction `*_free` associée (`NULL` est une opération nulle sûre) :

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

## 3. Guide étape par étape par langage et moteur de jeu/mobile

### 3.1 Python (`PyO3 0.23` + `maturin`)

- **Compilation et installation** :
  ```bash
  CUDA_VISIBLE_DEVICES= uv run maturin develop --release
  ```
- **Gestion du GIL et interopérabilité 33 DTypes** : Les points d'entrée Rust intensifs en calcul relâchent le GIL Python (`py.allow_threads(...)`), permettant aux workers Python multithread de passer à l'échelle sur tous les cœurs. `Tensor.tolist()` et l'ingestion de tampons prennent en charge les **33 DTypes SynOP** (`F32`, `F64`, `F16`, `BF16`, `FP8`, entiers et formats quantifiés) avec validation stricte de finitude.
- **Cœur sans dépendance vs intégration ML en direct** :
  - Le `.venv` sans dépendance exécute **100 % de SynOP** — calcul cœur, diagnostics, les 20 entraîneurs RL, le hub canonique `synop.translate`, `HubOracle` et `SourceRewriter` — sans `torch` ni `transformers`.
  - Installer `torch` et `transformers` active les portes de parité en direct `verify_pytorch_equivalence` et `verify_huggingface_live`.
  ```python
  import synop
  from synop import translate as st

  t = synop.Tensor.from_f32_finite([1.0, 2.0, 3.0, 4.0], [2, 2])
  assert t.tolist() == [[1.0, 2.0], [3.0, 4.0]]  # Supports all 33 SynOP DTypes
  dialects = st.supported_dialects()             # Zero external ML deps required
  ```
- **Cycle de vie mémoire et erreurs** : Les enveloppes `#[pyclass]` PyO3 lient les libérations `Arc`/box Rust natives à la finalisation des objets Python ; les erreurs Rust se traduisent en exceptions Python typées (`ValueError`, `RuntimeError`) sans aucune erreur de segmentation brute.
- **Pièges courants** :
  - Ne mélangez jamais `pip install` dans un environnement géré par `uv` ; utilisez toujours `uv run maturin develop`.
  - Préfixez les commandes de tests CPU par `CUDA_VISIBLE_DEVICES=` lorsqu'un entraînement GPU tourne sur la même machine.

### 3.2 TypeScript / JavaScript (`@synop-rs/synop`, Node-API v9)

- **Compilation et mise en place native** :
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-node --release
  SYNOP_PROFILE=release node ts/scripts/stage-native.mjs
  cd ts && npm run build && npm test
  ```
  `ts/scripts/stage-native.mjs` copie `target/<profile>/libsynop_node.{so,dylib,dll}` vers `ts/synop_node.node` et copie `generated/ts/synop_opschema.ts` vers `ts/src/_opschema_generated.ts`.
- **`Float32Array` zéro-copie et TC39 `using` / `Symbol.dispose`** : Les API numériques acceptent et renvoient directement `Float32Array` sur des tampons de tableaux typés Node-API v9 (zéro couplage aux en-têtes C++ V8). Chaque handle natif (`Tensor`, moniteurs de diagnostics, entraîneurs RL) implémente `[Symbol.dispose]()` pour une libération hors tas déterministe :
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
- **Gestion d'erreurs et typage** : Tous les échecs `SynopStatus` lèvent des objets JS `Error` standard portant le message de diagnostic Rust ; tout le paquet passe `tsc --noEmit` strict.
- **Pièges courants** :
  - Ne référencez pas un handle `using` après la sortie de son bloc (ou après un appel à `.dispose()`) ; SynOP protège contre le use-after-free et lève immédiatement une exception.
  - Passez `SYNOP_PROFILE=release` à `stage-native.mjs` pour les binaires release (`debug` par défaut).

### 3.3 C99 et C++20 (`cpp/include/synop/`)

- **Compilation et intégration CMake** :
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure
  ```
  Intégrez-le dans tout projet CMake :
  ```cmake
  target_include_directories(my_app PRIVATE ${SYNOP_ROOT}/cpp/include ${SYNOP_ROOT}/generated/include)
  target_link_libraries(my_app PRIVATE ${SYNOP_ROOT}/target/release/libsynop_ffi.so)
  ```
- **RAII `-fno-exceptions -fno-rtti`, `Expected<T>` et `TypedTensor` à zéro octet** :
  - Tous les en-têtes C99 passent `gcc -std=c99 -Wall -Wextra -Werror -pedantic` ; tous les en-têtes C++20 passent `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`.
  - Chaque handle (`synop::Tensor`, `synop::translate::OwnedCString`) est une enveloppe RAII uniquement déplaçable de 8 octets.
  - Les fonctions faillibles renvoient `synop::Expected<T>` (valeur `T` ou un `synop::ErrorInfo` fixe de 288 octets rempli via `synop_last_error_utf8`).
  - `synop::TypedTensor<FiniteState | MaskSafeState | UnverifiedState>` encode la sûreté numérique à la compilation avec **0 octet de surcoût à l'exécution** (`sizeof(TypedTensor<S>) == 8`) :
  ```cpp
  #include "synop/tensor.hpp"

  auto logits = synop::TypedTensor<synop::FiniteState>::from_f32_finite(raw_logits, dims);
  auto mask   = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(seq_len);
  if (!logits || !mask) {
      std::fprintf(stderr, "SynOP error %u: %s\n", logits.error().code, logits.error().message);
  }
  ```
- **Pièges courants** : Ne laissez jamais d'exceptions C++ se dérouler hors des callbacks C passés à `libsynop_ffi` ; marquez les callbacks `noexcept` et renvoyez un code d'erreur `SynopStatus`.

### 3.4 Unreal Engine 5.3+ (`unreal/Plugins/SynOP/`)

- **Hygiène des macros** : `CoreMinimal.h` d'Unreal et `Windows.h` définissent 15 macros notoirement envahissantes (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`). `cpp/tests/ue5_adapter_test.cpp` compile et exécute les 4 en-têtes du plugin UE5 avec chacune de ces macros prédéfinie avant inclusion.
- **Séparation UHT propre (`Source/SynOPRuntime/Public/`)** :
  - `SynopVecEnvBridge.h` : C++20 pur `synop::unreal::ISynopVecEnvHandler` et `FSynopVecEnvBridge` (compile de façon autonome sans Unreal Header Tool ; exécute les callbacks de manière synchrone sur le thread de jeu/simulation sans aucun thread caché).
  - `SynopVecEnvComponent.h` : `UCLASS()` de premier niveau `USynopVecEnvComponent : public UActorComponent, public synop::unreal::ISynopVecEnvHandler` prêt pour les acteurs Blueprint/C++ :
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
- **Empaquetage et installation** :
  ```bash
  # Validates SynOP.uplugin, builds synop-ffi (release), stages C/C++20 headers + synop_abi.h + native libs
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh
  # Optional flags: --skip-rust (re-stage existing libs) | --debug (stage target/debug)
  ```
  Le script remplit `unreal/Plugins/SynOP/Source/ThirdParty/SynOPFFI/` (`Include/synop/`, `GeneratedInclude/synop_abi.h`, `Lib/`). Copiez `unreal/Plugins/SynOP/` dans `<YourUE5Project>/Plugins/SynOP/`, activez `"SynOP"` dans votre `.uproject` et régénérez les fichiers de projet Visual Studio / Rider / Xcode.
- **Pièges courants** : Conservez toujours `*.generated.h` comme dernier `#include` dans les en-têtes UHT, et veillez à ce que `EndPlay()` appelle `Bridge.Shutdown()` avant la fermeture PIE (Play-In-Editor).

### 3.5 C# / .NET (`netstandard2.1` + `net8.0`) et Unity UPM (`com.synop.runtime`)

- **Double cible et édition de liens AOT IL2CPP** :
  - Compile proprement à la fois pour `netstandard2.1` (C# 9.0, Unity 2021.3+ Mono et AOT IL2CPP) et `.NET 8.0`.
  - `SynopNativeLib.LibName` sélectionne automatiquement `[DllImport("__Internal")]` sous `(UNITY_IOS || UNITY_TVOS || UNITY_VISIONOS || UNITY_WEBGL) && !UNITY_EDITOR` (liant statiquement `libsynop_ffi.a` dans le binaire IL2CPP) et `"synop_ffi"` partout ailleurs.
- **Callbacks sûrs IL2CPP et `Span<float>` / `NativeArray<float>` sans GC** :
  - Chaque callback RL/diagnostics passe par des trampolines statiques `[AOT.MonoPInvokeCallback(typeof(...))]` associés à un épinglage de contexte par `GCHandle` (zéro émission JIT à l'exécution ; `GCHandle.Free()` s'exécute automatiquement dans `drop_fn`).
  - Sous-classez `SynopVecEnvBehaviour` (`Runtime/Unity/SynopVecEnvBehaviour.cs`) pour des environnements RL Unity prêts à l'emploi, ou utilisez `SynopUnityExtensions` (`#if UNITY_5_3_OR_NEWER`) pour des transferts `NativeArray<float>` Burst/Jobs sans GC :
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
- **Empaquetage et installation dans Unity** :
  ```bash
  # Checks zero .asmdef same-directory collisions, builds synop-ffi + SynOP.dll, stages into UPM
  CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh
  # Optional flags: --skip-rust | --skip-dotnet | --debug
  ```
  Dans Unity Package Manager, cliquez sur **Add package from disk…** et sélectionnez `unity/Packages/com.synop.runtime/package.json`.
- **Pièges courants** : Ne passez jamais directement une lambda d'instance comme pointeur de fonction natif sous IL2CPP ; gardez les scripts propres à Unity dans `Runtime/Unity/` (avec `SynOP.Unity.asmdef`) afin d'éviter toute collision `.asmdef` avec `SynOP.dll`.

### 3.6 Java 23 Panama FFM (`jvm/synop-java`)

- **Compilation et tests** :
  ```bash
  CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
  cd jvm && ./gradlew :synop-java:test
  ```
- **Architecture sans JNI et cycle de vie déterministe** :
  - Lie les **1,759** symboles C99 et les **179** `StructLayout` directement via `java.lang.foreign.Linker`, `MethodHandle` et `MemorySegment` — zéro code répétitif C JNI.
  - Les appels à courte durée de vie allouent dans `try (Arena arena = Arena.ofConfined())` et libèrent les chaînes du tas Rust via `synop_string_free` dans des blocs `finally`.
  - `SyncVecEnv` épingle les callbacks `Linker.upcallStub` dans une `Arena.ofShared()` qu'il possède. Lors de `close()`, il **libère d'abord le handle natif Rust** (afin que Rust invoque `drop_fn` tant que les stubs d'upcall sont encore valides) **puis** ferme l'`Arena` des callbacks :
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
- **Pièges courants** : Passez `--enable-native-access=ALL-UNNAMED` sur JDK 23+ ; ne fermez jamais une `Arena` partagée de callbacks avant d'avoir fermé le handle natif propriétaire.

### 3.7 Android ART JNI et AAR (`jvm/synop-jni`, `jvm/synop-android`)

- **Pourquoi JNI sur Android** : Android ART cible Java 17 et n'inclut pas JDK 23 Panama FFM. `jvm/synop-jni` encapsule `libsynop_ffi.so` via un pont JNI C99 compact (**74 / 74** méthodes en parité) :
  - **`DirectByteBuffer` zéro-copie** : Utilise `ByteBuffer.allocateDirect(...).order(ByteOrder.nativeOrder())` (`GetDirectBufferAddress`) pour échanger des flottants sans copies de tableaux à chaque pas.
  - **Pont `SyncVecEnv` actif `JavaVM` + `GlobalRef`** : `SynopJniBridge` attache une `GlobalRef` JNI à votre `SynopEnvCallback` (`onReset`, `onStep`) et la libère proprement lorsque le handle natif d'environnement est libéré :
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
- **Empaqueter l'AAR Android** :
  ```bash
  # Prerequisites: ANDROID_NDK_HOME set, rustup targets aarch64-linux-android + x86_64-linux-android, `cargo install cargo-ndk`
  ./scripts/pack_android_aar.sh                 # Builds arm64-v8a + x86_64 (API 26) -> jvm/synop-android/src/main/jniLibs/
  cd jvm && ./gradlew :synop-android:assembleRelease
  ```
- **Pièges courants** : Un `ByteBuffer.allocate(...)` alloué sur le tas échoue à l'extraction d'adresse directe — utilisez toujours `allocateDirect(...)` ; passez `--arm64-only` à `pack_android_aar.sh` pour des compilations appareil plus rapides, et fermez `SyncVecEnv` dans `Activity.onDestroy`.

### 3.8 Kotlin Multiplatform et iOS (`jvm/synop-kmp`, `ios/`)

- **Architecture `expect` / `actual` dans `commonMain`** :
  `jvm/synop-kmp/src/commonMain/kotlin/rs/synop/kmp/` déclare une unique API Kotlin partagée (`SynopTranslateKmp`, tenseurs, diagnostics, RL) implémentée par trois cibles `actual` :
  - `jvmMain` → délègue à `:synop-java` (Java 23 Panama FFM).
  - `androidMain` → délègue à `:synop-jni` + noyaux de disposition/équivalence en Kotlin pur pour `SynopTranslateKmp`.
  - `iosMain` → lie directement `libsynop_ffi.a` + les 18 en-têtes ISO C99 (`cpp/include/synop/synop_c*.h`) via `cinterop` Kotlin/Native.
  ```kotlin
  // Shared commonMain code — compiles identically for JVM, Android, and iOS
  val receipt = SynopTranslateKmp.transpileHfConfig(configJson, targetDialect = "pytorch")
  val transposed = SynopTranslateKmp.transpose2dF32(weights, rows = 32, cols = 16)
  ```
- **Empaqueter `SynOPFFI.xcframework` (macOS + Xcode requis)** :
  ```bash
  # Prerequisites: macOS Xcode (`xcodebuild`), rustup targets aarch64-apple-ios & aarch64-apple-ios-sim
  ./scripts/pack_ios_xcframework.sh
  # Outputs: ios/build/SynOPFFI.xcframework (device arm64 + simulator arm64 + ios/module.modulemap)
  ```
- **Pièges courants** : `xcodebuild -create-xcframework` ne s'exécute que sous macOS (la CI Linux compile et vérifie `jvmMain` et `androidMain` avec `kotlinc -Werror`) ; encapsulez les objets Kotlin transmis aux callbacks C `iosMain` avec `kotlinx.cinterop.StableRef.create(obj)` et libérez-les dans `drop_fn`.

---

## 4. Génération de code SSOT du schéma d'opérateurs 6 langages (`synop-xtask`)

Les 6 langages hôtes restent verrouillés sur une unique Source de Vérité — `synop-opschema::CORE_OP_TABLE` et `SCHEMA_ABI_VERSION` — via `crates/synop-xtask`. Ne modifiez jamais manuellement les fichiers sous `generated/`.

### Flux de travail étape par étape pour ajouter un nouvel opérateur

1. **Enregistrez l'opérateur une seule fois** dans `crates/synop-opschema/` (`CORE_OP_TABLE`), en incrémentant `SCHEMA_ABI_VERSION` si la disposition binaire change.
2. **Exécutez le générateur 6 langages** :
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen
   ```
   Cela régénère atomiquement les 6 artefacts de schéma de langage :
   - `generated/include/synop_abi.h` — C99, C++20, Unreal Engine 5, iOS `cinterop`
   - `generated/python/synop_opschema.py` — Python
   - `generated/ts/synop_opschema.ts` — TypeScript (synchronisé vers `ts/src/_opschema_generated.ts` par `stage-native.mjs`)
   - `generated/csharp/SynopOpSchema.g.cs` — C# / .NET / Unity UPM
   - `generated/java/SynopOpSchema.java` — Java 23 / Android JNI
   - `generated/kotlin/SynopOpSchema.kt` — Kotlin Multiplatform
3. **Actualisez les paquets moteurs déployés** : Exécutez `node ts/scripts/stage-native.mjs`, `./scripts/pack_unreal_plugin.sh` et `./scripts/pack_unity_upm.sh` selon le besoin.
4. **Vérifiez l'absence totale de dérive (porte CI)** :
   ```bash
   CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
   ```
   Si le moindre fichier de schéma généré diverge de `CORE_OP_TABLE`, `--check` renvoie immédiatement un code de sortie non nul avant même l'exécution des suites de tests des langages en aval.

---

## 5. Liste de contrôle de vérification polyglotte de bout en bout

Avant de publier une version ou de modifier un symbole/POD C99, exécutez la suite complète de vérification polyglotte en local (en conservant `CUDA_VISIBLE_DEVICES=` dès que des tâches GPU sont actives) :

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

Chaque couche valide exactement le même cœur Rust compilé — ainsi, lorsque les six portes passent, vous disposez d'une parité de bout en bout en matière d'ABI, de disposition mémoire, de sûreté mémoire et de résultats numériques sur bureau, serveur, web, Unreal Engine 5, Unity, Android et iOS.
