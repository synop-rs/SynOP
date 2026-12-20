# Que sont l'OS PAL et le `dlopen` dynamique ?

:::tldr
- **Objectif** | Apprendre comment `synop_hal::pal` isole les appels OS derrière `dlopen`/`dlsym` à l'exécution, détecte `fork()` et bloque les attaques de chemin ZIP-slip.
- **Pipeline** | `LibrarySearchPolicy` -> `DynamicLib::open` -> `DriverProbeSpec::probe` -> `SymbolResolver` -> `ForkEpochStamp`
- **Garantie** | Zéro liaison à la compilation avec des SDK fournisseurs, zéro détournement DLL via CWD, `dlclose` sûr à la destruction conforme RFC 1857, et `PathNormalizer` de 0 octet.
:::

---

## 1. Qu'est-ce qu'un OS PAL ?

Une **couche d'abstraction de plateforme OS (PAL)** est la fine frontière entre SynOP et les API brutes du système d'exploitation. Dans `synop-hal`, `loader.rs` ne contient aucune branche `#[cfg(target_os)]` et délègue chaque appel OS à `OsPal` dans `backend.rs`.

Cette séparation garantit un chargement des pilotes, une résolution des symboles et des vérifications de chemin identiques sous Linux, Windows et macOS. L'absence de pilotes GPU retourne une valeur typée `DriverProbeResult::NotInstalled` au lieu de faire planter le démarrage.

:::cards
@card [MODULE 037] `OsPal` & `ForkEpochStamp`
Enveloppe POSIX `dlopen`/`dlsym`/`dlclose`/`dlerror` sans aucune crate externe. Stocke `(pid: u32, epoch: u64)` dans `ForkEpochStamp` pour détecter les processus enfants post-`fork()`.

@card [MODULE 040] `DynamicLib` & `RawSymbolPtr`
Détient le `RawLibHandle` via RAII et résout les symboles sous forme de valeurs `RawSymbolPtr` `!Send + !Sync`. `transmute_fn` vérifie à la compilation la taille et l'alignement des pointeurs de fonction.

@card [PROBE] `DriverProbeSpec` & `SymbolResolver`
Exécute une sonde à ouverture unique, sans TOCTOU, sur les noms candidats spécifiques à l'OS. Vérifie les symboles requis et `min_abi_version` avant de déplacer `Arc<DynamicLib>` dans `Found`.

@card [FIREWALL] `PathNormalizer` (0B ZST)
Rejette la traversée de chemin, les barres obliques inverses, les deux-points de lecteur, les octets de contrôle, les liens symboliques et les noms réservés Windows (`CON`..`LPT9`). Impose une limite de 4096 octets aux chemins relatifs.
:::

```mermaid
flowchart TD
    subgraph UPPER["Couche appelante (zéro cfg(target_os))"]
        SPEC["DriverProbeSpec::probe()<br/>candidats + symboles requis + min_abi_version"]:::copper
        PATH["Chargeur d'archive / plugin<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (pare-feu OS)"]
        POL["LibrarySearchPolicy<br/>SystemOnly / SystemAndBundled / ExplicitAbsPathOnly"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>RAII RawLibHandle + RawSymbolPtr"]:::teal
        FORK["ForkEpochStamp<br/>pid: u32 + epoch: u64"]:::teal
        OS["OsPal (backend.rs)<br/>POSIX dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["Résultats sûrs à l'exécution"]
        FOUND["DriverProbeResult::Found<br/>Arc&lt;DynamicLib&gt; + chemin + abi_version"]
        NONE["DriverProbeResult::NotInstalled<br/>Repli CPU propre"]
        BAD["DriverProbeResult::IncompatibleAbi<br/>symbole manquant ou ABI trop ancienne"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 2. Pourquoi `dlopen` au runtime surpasse la liaison SDK à la compilation

La liaison statique ou à la compilation aux SDK oblige chaque hôte de build à installer des toolkits fournisseurs de plusieurs gigaoctets. Pire, un binaire lié à `libcuda.so.1` échoue dans l'éditeur de liens dynamique de l'OS avant même le lancement de `main()` sur les machines CPU uniquement.

Les appels `dlopen` et `dlsym` à l'exécution reportent la découverte des pilotes au lancement. Un seul binaire en Rust pur se compile sans SDK CUDA, ROCm, Vulkan ou TPU et s'adapte au silicium réellement présent.

:::compare
@col bad Liaison SDK fournisseur à la compilation
- Exige les SDK CUDA, ROCm ou fournisseurs sur chaque poste développeur et runner CI.
- Nécessite des binaires ou wheels séparés pour les cibles CPU uniquement, CUDA 12.x et ROCm.
- Un pilote manquant interrompt le démarrage avant même que la gestion d'erreurs de l'application s'exécute.
- Un ordre `dlclose` non maîtrisé peut décharger des bibliothèques partagées pendant que des contextes GPU tournent encore.

@col good `dlopen` / `dlsym` SynOP à l'exécution (`synop_hal::pal`)
- Compile un binaire unique avec zéro toolkit SDK fournisseur installé.
- `DriverProbeSpec::probe()` ouvre chaque candidat une seule fois et retourne `Found`, `NotInstalled` ou `IncompatibleAbi`.
- `LibrarySearchPolicy` bloque par défaut le détournement de DLL depuis le répertoire de travail courant.
- Placer `_lib: Arc<DynamicLib>` en dernier champ de vtable garantit que les contextes GPU sont détruits avant `dlclose` (RFC 1857).
:::

---

## 3. Protéger `fork()` et bloquer le ZIP-slip

Deux bogues au niveau OS corrompent silencieusement les runtimes ML : hériter de contextes GPU actifs à travers un `fork()` Unix, et extraire des archives de modèles malveillantes hors du répertoire cible.

`multiprocessing` de Python utilise `fork()` par défaut sous Linux. Un processus enfant forké copie les handles de pilote du parent qui appartiennent désormais au mauvais processus, provoquant des blocages ou une corruption de la mémoire GPU.

`ForkEpochStamp::current()` capture `(std::process::id(), pid as u64)` à la création d'un contexte. Appeler `verify_current()` compare le PID et l'époque courants et retourne `Err((old_epoch, cur_epoch))` si un fork s'est produit.

```mermaid
sequenceDiagram
    autonumber
    participant Parent as Processus parent (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as Worker forké (PID 101)
    participant Zip as PathNormalizer (0B ZST)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing.fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — handle GPU périmé bloqué
    Note over Child,Zip: Avant de charger des plugins externes ou des archives :
    Child->>Zip: join_confined(base_dir, "../../evil.so")
    Zip-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. Appliquer `LibrarySearchPolicy` avant l'ouverture
`DynamicLib::open` rejette les octets NUL internes (`LoaderError::InteriorNul`). Sous `ExplicitAbsPathOnly`, les noms relatifs échouent avec `LoaderError::PolicyViolation`.

#### 2. Sonder une seule fois pour éliminer les courses TOCTOU
`DriverProbeSpec::probe()` appelle `DynamicLib::open_arc`, vérifie chaque `required_symbol` et exécute `abi_probe_fn` sur ce même handle. Aucune seconde recherche de chemin ni réouverture n'a lieu.

#### 3. Ordonner les champs de vtable selon la sûreté de destruction RFC 1857
Rust détruit les champs de structure du premier au dernier. Chaque `*ApiVTable` stocke `_lib: Arc<DynamicLib>` en **dernier** champ afin que les handles de pilote soient détruits avant `dlclose`.

#### 4. Valider les entrées d'archive et chemins explicites avec `PathNormalizer`
`validate_archive_entry` bloque les chaînes vides, les chemins dépassant 4096 octets, les octets `< 0x20`, `\`, `:`, le `/` initial, `.`, `..`, les `.`/` ` finaux et les noms réservés Windows (`CON`–`LPT9`). `join_confined` rejette ensuite tout lien symbolique ou point d'analyse existant (`LoaderError::SymlinkEscape`).
:::

---

## 4. Référence de l'API et de la politique de sécurité

:::details Matrice `LibrarySearchPolicy`, `PalError` et `LoaderError`
| Type / Variante | Taille / Règle | Rôle |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | Charge uniquement depuis les chemins de bibliothèques système OS ; bloque le détournement via CWD. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | Autorise les chemins système et les répertoires compagnons fournis. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | Exige un chemin absolu canonisé via `validate_explicit_library_path`. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | Pointeur de symbole `!Send + !Sync` ; assertion taille/alignement à la compilation dans `transmute_fn`. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | Détecte `fork()` lorsque `cur.pid != self.pid` ou `cur.epoch != self.epoch`. |
| `PathNormalizer` | `0 B` ZST | Bloque le ZIP-slip (`..`, `\`, `:`, `/` initial, octets de contrôle, `CON`–`LPT9`, liens symboliques). |
| `PalError` | `24 B` (`Copy`) | Énumération d'erreurs OS : `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | Énumération d'erreurs chargeur couvrant `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
