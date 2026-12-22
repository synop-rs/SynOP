# OS PAL et chargement dynamique de pilotes via `dlopen`

:::tldr
- **Problème résolu** | Lier directement les SDK GPU propriétaires à la compilation casse le build et l'exécution sur les machines dépourvues de SDK, tandis que `fork()` ou des chemins d'archives malveillants provoquent des pannes d'exécution et des failles de sécurité.
- **Chemin d'exécution** | Vérification de la politique de recherche -> ouverture unique (`dlopen`) -> validation des symboles requis et de la version ABI -> enregistrement de `ForkEpochStamp` -> validation de chemin (`PathNormalizer`)
- **Coût d'exécution** | Type de validation de chemin : `0 B` ; la découverte du pilote n'est effectuée qu'une seule fois à l'initialisation, et l'absence de pilote renvoie un état de repli CPU au lieu de terminer le processus.
:::

---

## 1. Terminologie essentielle à connaître

Voici la définition précise des termes liés au système d'exploitation et au chargeur dynamique utilisés dans ce document.

- **`OS PAL` (Operating System Platform Abstraction Layer, couche d'abstraction du système d'exploitation)** : fine couche qui dissimule les différences d'ouverture de fichiers, de chargement de bibliothèques et de règles de chemins entre Linux, Windows et macOS derrière une interface commune unique. Le code supérieur appelle les mêmes fonctions sans branchement conditionnel spécifique à l'OS.
- **Édition de liens dynamique et `dlopen` / `dlsym` / `dlclose`** :
  - **L'édition de liens à la compilation** associe dès la construction du programme des bibliothèques externes comme `libcuda.so.1`. Si ce fichier est absent sur la machine cible, le programme s'arrête avant même d'exécuter `main()`.
  - **`dlopen`** est la fonction du système d'exploitation qui ouvre une bibliothèque partagée (`.so`/`.dll`/`.dylib`) **pendant l'exécution**. **`dlsym`** recherche par nom l'adresse de la fonction souhaitée dans la bibliothèque ouverte, et **`dlclose`** décharge la bibliothèque de la mémoire une fois son utilisation terminée.
- **`ABI` (Application Binary Interface, interface binaire d'application)** : contrat binaire (noms de fonctions, tailles des arguments, disposition des structures, version) que deux composants compilés doivent respecter pour s'appeler et échanger des données. Si une version de pilote trop ancienne ne correspond pas à l'`ABI`, un appel peut immédiatement corrompre la mémoire.
- **`TOCTOU` (Time-Of-Check to Time-Of-Use)** : situation de compétition dans laquelle un fichier est remplacé entre le moment où son existence est **vérifiée** et celui où il est effectivement **ouvert**. Vérifier immédiatement les symboles et la version sur le descripteur déjà ouvert élimine cette fenêtre.
- **`fork()`** : appel système Linux/Unix qui duplique un processus parent actif pour créer un processus enfant. C'est le mode par défaut de `multiprocessing` en Python ; hériter directement d'un handle de pilote GPU actif dans l'enfant entraîne des blocages (`hang`) ou une corruption mémoire à cause de l'incohérence d'identifiant de processus.
- **Détournement de `CWD` (Current Working Directory Hijacking)** : attaque consistant à placer un faux `libcuda.so` ou `foo.dll` dans le répertoire de travail courant afin d'amener le programme à charger un fichier malveillant à la place du pilote système légitime.
- **Traversée de chemin / `ZIP-slip` et liens symboliques** : vulnérabilité où un nom d'entrée d'archive ou de greffon contient une remontée de dossier (`../../evil.so`) pour écraser ou lire des fichiers hors du répertoire autorisé. Comme un **lien symbolique** pointe vers un autre chemin, le suivre sans contrôle permet de sortir du dossier confiné.
- **`RAII` (Resource Acquisition Is Initialization)** : motif où un objet acquiert une ressource à sa création et la libère automatiquement lorsqu'il atteint la fin de sa durée de vie (`Drop`). Cela réduit les oublis d'appel à `dlclose` et les erreurs d'ordre de libération.

---

## 2. Le problème et l'approche de SynOP

Si des SDK GPU comme CUDA, ROCm ou Vulkan sont liés directement à la compilation, chaque poste de développement et chaque exécuteur CI doit installer des toolkits de plusieurs Go. Plus grave encore, dans un environnement CPU uniquement, le processus échoue immédiatement sur une erreur de l'éditeur de liens dynamique avant même d'atteindre le code de gestion d'erreur.

SynOP isole les appels au système d'exploitation dans `OsPal` (`synop_hal::pal`) et reporte la découverte des fichiers de pilotes ainsi que la résolution des symboles à l'exécution (`dlopen`/`dlsym`). Quatre règles garantissent la stabilité et la sécurité à l'exécution :

1. **Restriction des chemins de recherche** : par défaut, seuls les répertoires de bibliothèques système sont autorisés afin de bloquer le détournement via le `CWD`.
2. **Sonde en ouverture unique** : le fichier n'est ouvert qu'une seule fois, et la présence des symboles requis ainsi que la version minimale d'`ABI` sont vérifiées sur ce même handle pour supprimer tout `TOCTOU`.
3. **Ordre de libération figé** : la structure de possession est organisée pour que `dlclose` ne s'exécute qu'après la libération complète du contexte GPU et des ressources associées.
4. **Blocage de `fork()` et des sorties de répertoire** : un horodatage de processus (`ForkEpochStamp`) et une normalisation de chemin (`PathNormalizer`) rejettent les handles dupliqués dans les enfants et les attaques `ZIP-slip`.

---

## 3. Architecture principale

:::cards
@card [Couche OS] `OsPal` (`backend.rs`)
Encapsule les appels POSIX `dlopen`/`dlsym`/`dlclose`/`dlerror` sans aucune crate externe. Le module supérieur (`loader.rs`) ne contient aucune branche conditionnelle spécifique à l'OS (`#[cfg(target_os)]`).

@card [Handle de bibliothèque] `DynamicLib` · `RawSymbolPtr`
Possède le handle de bibliothèque ouvert en `RAII` et extrait les adresses de fonctions sous forme de pointeurs de symboles non transférables entre threads. La taille et l'alignement sont vérifiés à la compilation lors de la conversion en pointeur de fonction.

@card [Sonde] `DriverProbeSpec` · `SymbolResolver`
Ouvre chaque nom de fichier candidat une seule fois pour contrôler la liste des symboles requis et la version minimale d'`ABI`. Le résultat est renvoyé explicitement sous l'une des trois variantes : `Found`, `NotInstalled` (repli CPU sûr) ou `IncompatibleAbi`.

@card [Pare-feu de chemins] `PathNormalizer` (`0 B`)
Bloque les remontées de répertoire (`..`), les antislashs (`\`), les deux-points de lecteur (`:`), les caractères de contrôle, les chemins dépassant `4096 B`, les évasions par lien symbolique et les noms réservés Windows (`CON`–`LPT9`).
:::

```mermaid
flowchart TD
    subgraph UPPER["Couche supérieure (sans branchement conditionnel OS)"]
        SPEC["DriverProbeSpec::probe()<br/>Liste candidate · Symboles requis · ABI minimale"]:::copper
        PATH["Chargeur d'archive / greffon<br/>PathNormalizer::join_confined()"]:::copper
    end

    subgraph PAL_MOD["synop_hal::pal (Abstraction OS · Frontière de sécurité)"]
        POL["LibrarySearchPolicy<br/>Politique anti-détournement CWD"]:::teal
        LIB["DynamicLib + SymbolResolver<br/>Ouverture unique · Cycle de vie RAII"]:::teal
        FORK["ForkEpochStamp<br/>Détection de divergence PID parent/enfant"]:::teal
        OS["OsPal (backend.rs)<br/>dlopen / dlsym / dlclose"]:::teal
    end

    subgraph OUT["Résultat explicite à l'exécution"]
        FOUND["Found<br/>Arc&lt;DynamicLib&gt; + chemin + version ABI"]
        NONE["NotInstalled<br/>Repli CPU sans crash"]
        BAD["IncompatibleAbi<br/>Symbole manquant ou version ABI insuffisante"]
    end

    SPEC --> POL --> LIB --> OS
    PATH --> OS
    LIB --> FORK
    OS --> FOUND & NONE & BAD
```

---

## 4. Comparaison avec l'approche classique

:::compare
@col bad Liaison directe aux SDK propriétaires à la compilation
- Nécessite l'installation des SDK CUDA/ROCm sur chaque poste de développement et exécuteur CI.
- Oblige à compiler et distribuer des binaires ou paquets distincts pour CPU seul, chaque version de CUDA et ROCm.
- Sur une machine sans pilote, le processus s'arrête avant d'exécuter la gestion d'erreurs.
- Un appel prématuré à `dlclose` peut décharger du code GPU encore actif et provoquer un crash.

@col good Chargement dynamique `dlopen` / `dlsym` de SynOP (`synop_hal::pal`)
- Se compile en un binaire unique sans SDK propriétaire.
- N'ouvre chaque candidat qu'une fois et renvoie `Found`, `NotInstalled` ou `IncompatibleAbi` de manière sûre vis-à-vis des types.
- `LibrarySearchPolicy` bloque par défaut le détournement de bibliothèques depuis le répertoire de travail courant (`CWD`).
- En plaçant `_lib: Arc<DynamicLib>` en dernier champ de chaque structure vtable, le contexte GPU est libéré avant l'appel à `dlclose`.
:::

---

## 5. Détection de `fork()` et blocage des évasions de chemin

Lorsqu'un programme Python utilise la méthode `fork()` de `multiprocessing`, le handle de pilote GPU ouvert par le parent est dupliqué tel quel dans le processus enfant. SynOP enregistre `(pid, epoch)` dans `ForkEpochStamp` à la création du handle, puis compare cette valeur avec l'identifiant de processus courant via `verify_current()` avant toute utilisation. En cas d'écart, l'usage de l'ancien handle GPU est immédiatement refusé.

De plus, lors de l'ouverture d'un greffon sidecar ou d'une archive de modèle, `PathNormalizer` applique d'abord une validation lexicale (`validate_archive_entry`), puis bloque toute évasion par lien symbolique sur le système de fichiers réel (`join_confined`).

```mermaid
sequenceDiagram
    autonumber
    participant Parent as Processus parent (PID 100)
    participant Pal as OsPal / DynamicLib
    participant Child as Enfant forké (PID 101)
    participant Guard as PathNormalizer (0 B)

    Parent->>Pal: DynamicLib::open_arc("libcuda.so.1", SystemOnly)
    Pal-->>Parent: Arc&lt;DynamicLib&gt; + ForkEpochStamp(pid=100, epoch=100)
    Parent->>Child: multiprocessing fork()
    Child->>Pal: stamp.verify_current()
    Pal-->>Child: Err((100, 101)) — Ancien handle GPU dupliqué bloqué
    Note over Child,Guard: Juste avant le chargement d'un greffon ou d'une archive :
    Child->>Guard: join_confined(base_dir, "../../evil.so")
    Guard-->>Child: Err(LoaderError::PathTraversal)
```

:::steps
#### 1. Politique de recherche et validation de chaîne avant ouverture
`DynamicLib::open` rejette tout chemin contenant un octet NUL interne (`\0`) (`LoaderError::InteriorNul`). Sous la politique `ExplicitAbsPathOnly`, tout chemin relatif est bloqué avec `LoaderError::PolicyViolation`.

#### 2. Validation des symboles et de l'ABI sur un handle unique
`DriverProbeSpec::probe()` vérifie tous les `required_symbol` et `abi_probe_fn` sur le même handle retourné par `DynamicLib::open_arc`. Comme il n'y a ni nouvelle recherche ni réouverture du chemin, aucun `TOCTOU` ne peut survenir.

#### 3. Disposition des champs pour garantir l'ordre de libération
Rust libère les champs d'une structure dans leur ordre de déclaration (du premier au dernier, RFC 1857). Le champ `_lib: Arc<DynamicLib>` étant placé en dernier dans chaque `*ApiVTable`, `dlclose` n'est appelé qu'après la destruction complète des handles GPU sous-jacents.

#### 4. Double validation des entrées d'archive et des chemins réels
`validate_archive_entry` filtre les chaînes vides, les longueurs supérieures à `4096 B`, les octets de contrôle (`< 0x20`), `\`, `:`, les `/` initiaux, `.`, `..`, les `.`/espaces finaux et les noms réservés Windows (`CON`–`LPT9`), puis `join_confined` refuse les évasions par liens symboliques et points de réanalyse (`reparse points`).
:::

---

## 6. Limites actuelles et points d'attention

- **Mode recommandé pour Python `multiprocessing`** : bien que `ForkEpochStamp` bloque l'utilisation d'un handle corrompu après `fork()`, il est recommandé d'utiliser le mode de démarrage `spawn` pour exploiter le GPU depuis plusieurs workers.
- **Environnement de validation hors ligne** : sur une machine dépourvue de pilote GPU ou lorsque `CUDA_VISIBLE_DEVICES=` est vide, le moteur passe en `NotInstalled` / repli CPU ; le chargement effectif des pilotes CUDA/ROCm ne peut donc être confirmé que sur un nœud disposant du matériel correspondant.

---

:::details Spécification d'implémentation (`LibrarySearchPolicy` · `PalError` · `LoaderError`)
| Type / Variante | Taille / Règle | Rôle |
| :--- | :--- | :--- |
| `LibrarySearchPolicy::SystemOnly` | `u8` (`0`) | Charge uniquement depuis les chemins système de l'OS afin d'empêcher le détournement `CWD`. |
| `LibrarySearchPolicy::SystemAndBundled` | `u8` (`1`) | Autorise les chemins système ainsi que le répertoire sidecar embarqué. |
| `LibrarySearchPolicy::ExplicitAbsPathOnly` | `u8` (`2`) | Autorise uniquement un chemin absolu validé par `validate_explicit_library_path`. |
| `RawSymbolPtr` | `#[repr(transparent)] NonNull<c_void>` | Pointeur de symbole `!Send + !Sync` ; `transmute_fn` vérifie taille et alignement à la compilation. |
| `ForkEpochStamp` | `pid: u32` + `epoch: u64` | Détecte un `fork()` si `cur.pid != self.pid` ou `cur.epoch != self.epoch`. |
| `PathNormalizer` | `0 B` ZST | Bloque `ZIP-slip`, traversée de chemin, évasion par lien symbolique, octets de contrôle et `CON`–`LPT9`. |
| `PalError` | `24 B` (`Copy`) | `NotFound`, `SymbolNotFound`, `PermissionDenied`, `InvalidArgument`, `OsRaw`. |
| `LoaderError` | `Display + Error + Send + Sync` | `LibraryNotFound`, `LoadFailed`, `SymbolNotFound`, `IncompatibleAbi`, `PolicyViolation`, `PathTraversal`, `SymlinkEscape`, `InteriorNul`, `InvalidUtf8Path`. |
:::
