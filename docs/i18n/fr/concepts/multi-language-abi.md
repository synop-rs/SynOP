# Support multi-langages et ABI inter-langages

:::tldr
- **Objectif (support multi-langages)** | Plutôt que de réécrire le cœur du moteur de deep learning 6 fois, **un seul cœur Rust est partagé avec les mêmes performances et le même comportement entre 6 langages : Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin · Rust**.
- **Solution (ABI C99 inter-langages)** | Une **ABI C99 pure** (`libsynop_ffi`, `1 798` symboles), plus petit dénominateur commun entre tous ces langages, sert de frontière intermédiaire protégée par `ffi_guard` (pare-feu de panique `catch_unwind`), un `ErrorSlot` TLS `!needs_drop` de `1032 o` et une **vérification de taille POD sur 4 niveaux** (`180` structures), afin de bloquer à la source les plantages inter-langages et la corruption mémoire.
- **Écosystème pris en charge** | Python (`PyO3`, recherche et entraînement) · TypeScript (`Node-API v9`, web/serveur) · C99/C++20 (`-fno-exceptions -fno-rtti`, Unreal/embarqué) · C# (`netstandard2.1` + IL2CPP Unity) · Java 23 (`Panama FFM`) / Kotlin (backends Android/iOS).
:::

---

## 1. Pourquoi utiliser une ABI inter-langages pour le support multi-langages ?

Les modèles d'IA sont généralement conçus en Python, mais leur déploiement s'effectue dans des **environnements linguistiques hétérogènes** : serveurs web (TypeScript), moteurs de jeu (C++/Unreal · C#/Unity), backends d'entreprise et mobiles (Java/Kotlin · Android/iOS) ou runtimes système (Rust/C).

L'approche la plus courante consiste à réimplémenter le moteur dans chaque langage, ce qui introduit des divergences numériques d'un langage à l'autre et multiplie par 6 le coût de maintenance. SynOP adopte la stratégie inverse : **implémenter un unique cœur Rust et exposer devant lui une « ABI inter-langages » (spécification C99) que tous les langages comprennent à l'identique**.

```mermaid
flowchart TD
    CORE["Cœur Rust SynOP unique (22 crates : calcul, entraînement, distribué, serving, diagnostic)"]:::copper
    ABI["Solution : frontière ABI C99 inter-langages commune (libsynop_ffi : 1 798 symboles + 180 POD)"]:::teal
    FW["Garde-fous de frontière : PanicFirewall + ErrorSlot 1032 o + vérification POD 4 niveaux"]:::slate
    PY["Python (liaison directe PyO3) : recherche · entraînement · Jupyter"]:::copper
    TS["TypeScript (liaison directe Node-API v9) : web · serveurs API"]:::copper
    CPP["C99 / C++20 : Unreal · embarqué · système"]:::teal
    CS["C# / .NET / Unity (IL2CPP) : jeu · bureau"]:::teal
    JVM["Java 23 (Panama FFM) / Kotlin : backend · Android/iOS"]:::teal

    CORE --> ABI
    ABI --> FW
    CORE --> PY
    CORE --> TS
    FW --> CPP
    FW --> CS
    FW --> JVM
```

Ce schéma résume l'ensemble de la stratégie multi-langages de SynOP :
- **Python (`PyO3`) et TypeScript (`Node-API v9`)** se connectent directement au cœur Rust via leurs interfaces d'extension natives.
- **C99/C++20, C#/Unity et Java 23/Kotlin** appellent le même cœur à travers l'**ABI C99 commune (`libsynop_ffi`)**.
- Les sections suivantes détaillent le fonctionnement concret du **pare-feu (`PanicFirewall`) et de la vérification POD sur 4 niveaux** qui garantissent la fiabilité de cette ABI inter-langages en production.

---

## 2. Terminologie essentielle

- **ABI (*Application Binary Interface*)** : contrairement à l'API (noms de fonctions), l'ABI fixe au niveau binaire compilé **dans quels registres passent les arguments, à quel décalage d'octets se trouve chaque champ et qui libère la mémoire**. La disposition interne des types Rust pouvant varier d'une version du compilateur à l'autre, elle ne peut jamais être exposée telle quelle.
- **FFI (*Foreign Function Interface*)** : passerelle permettant à Python, C#, Java ou C++ d'appeler directement les fonctions d'une bibliothèque partagée native (`libsynop_ffi.so` / `.dll` / `.dylib`).
- **Déroulement de pile (*Stack Unwinding*) et comportement indéfini (UB)** : lors d'une panique Rust, la pile est remontée en exécutant les destructeurs. Si ce déroulement traverse une frontière `extern "C"`, le runtime C/JVM/CLR ne sait pas interpréter les cadres Rust, ce qui constitue un **comportement indéfini** (plantage immédiat ou corruption mémoire).
- **POD (*Plain Old Data*, disposition fixe `#[repr(C)]`)** : structure de données simple (`!needs_drop`) sans constructeur, destructeur ni indirection cachée, dotée d'une **taille en octets et d'un agencement de champs C fixes** lisibles bit à bit depuis C#, Java ou C++.
- **TLS (*Thread-Local Storage*) et sûreté `dlclose`** : tampon d'erreur global propre à chaque thread. S'il contenait un `String` sur le tas doté d'un destructeur, un hôte déchargeant la bibliothèque via `dlclose()` puis terminant le thread déclencherait l'exécution d'un **destructeur déjà démappé**, provoquant un segfault.
- **Poignée opaque (*Opaque Handle*)** : pointeur de 8 octets masquant la structure Rust interne (`SynopTensorHandle*`, etc.). L'hôte ne manipule jamais son contenu et passe exclusivement par les fonctions de création/appel/libération (`synop_*_free`).

---

## 3. Problèmes rencontrés et approche de SynOP

Déployer un moteur de deep learning polyglotte en production (moteur de jeu Unity/Unreal, backend JVM, serveur Python/Node) expose typiquement à 4 failles de frontière :

1. **Fuite de panique** : un `unwrap()` ou dépassement d'indice interne traversant `extern "C"` tue immédiatement tout le processus hôte de façon irrécupérable.
2. **NULL et tranches invalides** : déréférencer sans garde un pointeur NULL ou une longueur erronée transmise par un runtime à ramasse-miettes ou du code non géré provoque un segfault instantané.
3. **Plantage après `dlclose` / `FreeLibrary`** : lors du rechargement à chaud de greffons, le destructeur retardé d'un objet d'erreur TLS sur le tas saute vers une adresse mémoire déjà libérée.
4. **Décalage silencieux de padding de structure** : si un seul en-tête C, `[StructLayout]` C# ou `MemoryLayout` Java diverge de 4 octets, les champs se mélangent sans erreur et corrompent les valeurs numériques.

SynOP bloque ces risques à la racine grâce à `crates/synop-ffi/src/firewall.rs` et au **verrouillage de disposition à la compilation et aux tests sur 4 niveaux** :
- Chaque point d'entrée `extern "C"` est encapsulé dans `ffi_guard` (`catch_unwind`), transformant toute panique en code d'état `SYNOP_ERR_PANIC` (`255`).
- Les gardes `NonNull`, tranche et finitude rejettent tout NULL avec `SYNOP_ERR_NULL_POINTER` (`1`) et tout `NaN`/`±Inf` avec `SYNOP_ERR_NON_FINITE` (`3`).
- `ErrorSlot` est une structure `Copy` de `1032 o` initialisée en `const` (`code: u32`, `len: u32`, `msg: [u8; 1024]`) avec preuve à la compilation de `!needs_drop::<ErrorSlot>()`, supprimant les plantages `dlclose`.
- Avec `SYNOP_SCHEMA_ABI_VERSION` de `synop-opschema` comme source unique de vérité (SSOT), les 4 niveaux (**Rust → C99/C++20 → C# → Java 23 Panama**) vérifient systématiquement `size_of` / `_Static_assert` / `Unsafe.SizeOf` / `byteSize()`.

---

## 4. Architecture principale

:::cards
- **`ffi_guard` (`PanicFirewall`)** | Capture toutes les paniques et `Err` Rust via `catch_unwind(AssertUnwindSafe(f))` et les convertit en `SynopStatus` (`u32`) de largeur fixe
- **`ErrorSlot` `!needs_drop` de `1032 o`** | `code: u32` + `len: u32` + `msg: [u8; 1024]` (`1023 o` max + NUL). Aucun appel de destructeur lors d'un `dlclose`/`FreeLibrary`
- **Gardes d'entrée et poignées opaques 8 o** | `require_non_null` et `require_slice` rejettent NULL et retournent un `&[]` sûr sans déréférencement pour la longueur `0` ; `synop_*_free` est sans effet sur NULL
- **Verrouillage de disposition POD sur 4 niveaux** | Assertions compile-time Rust `size_of`/`!needs_drop` → C99 `_Static_assert` & C++20 `static_assert` → C# `Unsafe.SizeOf<T>()` → Java 23 `ValueLayout` & `byteSize()`
:::

```mermaid
flowchart TD
    SSOT["Source unique de vérité : synop-opschema (SCHEMA_ABI_VERSION)"]:::copper
    L1["Niveau 1 Rust (synop-ffi) : assertion compile-time size_of et !needs_drop"]:::teal
    L2["Niveau 2 C99 / C++20 (cpp/include) : _Static_assert / static_assert"]:::teal
    L3["Niveau 3 C# / .NET / Unity : validation unitaire Unsafe.SizeOf<T>()"]:::teal
    L4["Niveau 4 Java 23 Panama / Kotlin : validation structLayout et byteSize()"]:::teal
    NAT["Python (PyO3) et TypeScript (Node-API v9) : liaison directe ABI Rust"]:::copper

    SSOT --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    SSOT --> NAT
```

---

## 5. Différences par rapport à l'approche classique

:::compare
- **`extern "C"` non protégé et TLS sur le tas** | Toute panique Rust franchit la frontière et tue immédiatement le processus par UB. Sans contrôle de pointeurs bruts, l'hôte JVM/CLR/Python subit des segfaults et le destructeur TLS plante après `dlclose`.
- **`PanicFirewall` SynOP + vérification POD 4 niveaux** | Chaque appel traverse `ffi_guard` et les gardes `NonNull` pour retourner un `SynopStatus` structuré. Le TLS `!needs_drop` de `1032 o` sécurise `dlclose` et tout écart de taille ou padding échoue immédiatement à la compilation ou au test.
:::

---

## 6. Flux d'exécution et correspondance sur 6 langages

:::steps
1. **Verrouillage Rust (niveau 1)** : chaque POD `#[repr(C)]` fixe taille et absence de destructeur à la compilation via `const _: () = { assert!(size_of::<T>() == N); assert!(!needs_drop::<T>()); };`.
2. **Validation des en-têtes C99 / C++20 (niveau 2)** : `SYNOP_STATIC_ASSERT` dans `generated/include/synop_abi.h` et `static_assert` C++20 imposent la correspondance des tailles et décalages (compatible `-fno-exceptions -fno-rtti`).
3. **Validation des runtimes managés (niveaux 3 et 4)** : C# vérifie ses structures blittables par `Unsafe.SizeOf<T>()` ; Java 23 Panama contrôle la taille exacte via `MemoryLayout.structLayout(...)` + `byteSize()` avant tout appel descendant.
4. **Protocole d'appel runtime protégé** : à chaque entrée `extern "C"`, `ffi_guard` efface l'`ErrorSlot` du thread puis exécute l'opération ; en cas d'erreur ou de panique, elle retourne `SynopStatus` et l'hôte lit le message UTF-8 via `synop_last_error_utf8(&len)`.
5. **Parité sur 6 langages** : les `1 798` symboles C99 et `180` POD fixes fonctionnent avec le même contrat de codes d'état et d'erreurs sur **Rust · Python (`synop`) · TypeScript (`synop-node`) · C99/C++20 · C#/Unity · Java 23/Kotlin**.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Host as Hôte (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-*)
    participant TLS as ErrorSlotTLS (1032 o Copy)

    Host->>Firewall: Appel extern C (pointeurs bruts, scalaires)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt Succès normal
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / non fini / erreur opérateur
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&len)
    else Panique Rust capturée
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, panic message)
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&len)
    end
```

---

## 7. Limites actuelles et points d'attention

- **Profil de compilation `panic = "abort"`** : le `catch_unwind` de `ffi_guard` ne capture les paniques qu'avec `panic = "unwind"` (défaut). Passer le profil release à `panic = "abort"` empêche le retour de `SYNOP_ERR_PANIC` et termine immédiatement le processus.
- **Longueur et durée de vie du message d'erreur** : `ErrorSlot` étant fixé à `1032 o`, tout message UTF-8 dépassant `1023 o` est tronqué. Le pointeur retourné par `synop_last_error_utf8` ne reste valide que **jusqu'à la prochaine erreur FFI sur le même thread** ; l'hôte doit le copier s'il souhaite le conserver.
- **Propriété des tampons hôtes** : `require_slice` et `require_slice_mut` garantissent uniquement la sûreté face à NULL et à la longueur `0`. S'assurer que la mémoire pointée contient bien `len` éléments valides sans course de données reste la responsabilité du langage appelant (C/C++/C#/Java).

---

:::details Spécification d'implémentation (codes `SynopStatus`, `ErrorSlot` et POD fixes représentatifs)

| Symbole / Structure | Valeur / Taille | Alignement / Règle | Source / Niveau vérifié |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | Retour normal | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | Rejet NULL par `NonNull::new` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | Indice, forme ou capacité tampon hors bornes | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | `NaN` / `±Inf` en entrée de domaine ou tenseur | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | Correspondance `ComputeError` générique | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | Erreur RL lorsque la feature `framework` est active | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | Capture `catch_unwind` par `ffi_guard` | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 o` | `Copy`, `!needs_drop`, `1023 o` max + NUL | `firewall.rs` |
| `SynopDeviceHandle` | `8 o` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 o` | `align(4)` ; deux `u32` + quatre drapeaux `u8` | Vérifié 4 niveaux |
| `SynopVisionBox4` | `16 o` | POD boîte englobante `!needs_drop` | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 o` | `align(8)` ; cinq métriques `f64` | Vérifié 4 niveaux |
| `SynopServeSamplingParams` | `48 o` | POD paramètres d'échantillonnage | Vérifié 4 niveaux |
| `SynopTensorShapeSpec` | `72 o` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 o` | POD configuration d'entraîneur Flow-GRPO | `rl_trainers.rs` |
| `SynopVisionLayerCatalog` | `128 o` | Table de tailles de couches vision `!needs_drop` | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 o` | POD instantané de métadonnées tensorielles | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 o` | POD résumé de carte de modèle | `model.rs`, `synop_c_model.h` |
:::
