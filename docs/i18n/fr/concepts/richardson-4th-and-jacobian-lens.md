# Différences d'ordre 4 de Richardson et `JacobianLens`

:::tldr
- **Objectif** | Vérifier les dérivées analytiques de l'autodiff au-delà du plancher de bruit d'ordre 2 grâce aux différences finies `Richardson4th`, aux contrôles adjoints JVP/VJP sans matrice et au profilage spectral `JacobianLens`.
- **Pipeline** | `GradientChecker` (`Richardson4th` `O(h^4)`, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`) -> `JacobianLens` (SVD cyclique exacte de Jacobi pour `min(in, out) <= 32`, sinon Hutchinson + itération de sous-espace MGS).
- **Garantie** | `#![forbid(unsafe_code)]` dans tout `synop-inspect`, produits scalaires compensés de Kahan, sondes `PhiloxRng` déterministes et détection précoce des couches évanescentes, explosives ou de rang effondré.
:::

---

## 1. Deux contrôles complémentaires d'intégrité des gradients

Les tests unitaires sur des valeurs scalaires de perte ratent des bogues subtils de passe backward tels que des projections transposées, des masques oubliés ou des erreurs d'échelle. `synop-inspect` sépare la vérification d'exactitude (`GradientChecker`) du profilage de stabilité spectrale (`JacobianLens`).

Les deux modules s'exécutent en `f64` Rust pur avec des sondes `PhiloxRng` déterministes et zéro dépendance externe.

:::cards
@card [FD STENCIL] `Richardson4th` (`grad_checker.rs`)
Annule le terme d'erreur de Taylor en $O(h^2)$ des différences centrées en combinant les pas $h$ et $h/2$. Utilise `eps = 1e-3` par défaut, atteignant une précision de troncature $O(h^4)$ sans réduire $h$ jusqu'à une annulation sévère en virgule flottante.

@card [ADJOINT] `check_adjoint_vjp_jvp` (`grad_checker.rs`)
Teste l'identité sans matrice $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$ sur `16` paires de sondes gaussiennes déterministes à l'aide de produits scalaires compensés de Kahan (`kahan_dot`). Détecte les bogues JVP/VJP en $O(1)$ évaluations par sonde.

@card [SPECTRUM] `JacobianLens` (`jacobian_lens.rs`)
Extrait les valeurs singulières $\sigma_{\max}, \sigma_{\min}$, le conditionnement $\kappa$, le gain quadratique moyen $\chi_1$, le rang stable et le rang effectif de Shannon. Bascule automatiquement entre la SVD cyclique exacte de Jacobi et l'itération de sous-espace aléatoire sans matrice.

@card [ISOMETRY] `DynamicalIsometryProfile` (`jacobian_lens.rs`)
Accumule $\ln \sigma_{\max}$ sur les couches ordonnées et signale `worst_vanishing_layer`, `worst_exploding_layer` et `worst_rank_collapse_layer` avant qu'un run complet d'entraînement ne gaspille du calcul.
:::

```mermaid
flowchart TD
    subgraph GC["Exactitude des dérivées (grad_checker.rs)"]
        FD["FiniteDiffMethod::Richardson4th<br/>(-f(x+h)+8f(x+h/2)-8f(x-h/2)+f(x-h)) / 6h"]:::copper
        ADJ["check_adjoint_vjp_jvp()<br/>&lt;Jv, u&gt; == &lt;v, J^T u&gt; (kahan_dot)"]:::copper
        HES["check_hessian_symmetry()<br/>&lt;u, Hv&gt; == &lt;v, Hu&gt;"]:::copper
    end

    subgraph JL["Santé spectrale (jacobian_lens.rs)"]
        DIM{"min(in_dim, out_dim) &lt;= 32?"}:::teal
        EXACT["J exact via JVP/VJP<br/>SVD cyclique de Jacobi sur matrice de Gram"]:::teal
        MF["Aléatoire sans matrice<br/>Frobenius Hutchinson + sous-espace MGS"]:::teal
        ISO["DynamicalIsometryProfile<br/>chi_1, stable_rank, gain log cumulé"]:::teal
    end

    FD --> GC_OUT["GradCheckReport<br/>|a - n| &lt;= atol + rtol * |n|"]:::copper
    ADJ --> GC_OUT
    HES --> GC_OUT
    DIM -->|"Oui"| EXACT --> ISO
    DIM -->|"Non"| MF --> ISO
```

---

## 2. Dérivation centrée d'ordre 2 vs. Richardson d'ordre 4

Développer une fonction lisse $f(x)$ en série de Taylor donne la différence centrée symétrique au pas $t$ :

$$
D_2(t) = \frac{f(x + t) - f(x - t)}{2t} = f'(x) + \frac{f'''(x)}{6} t^2 + \frac{f^{(5)}(x)}{120} t^4 + O(t^6)
$$

Évaluer $D_2$ en $t = h$ et $t = h/2$ isole l'erreur en $t^2$ avec un rapport $4\times$. L'extrapolation de Richardson annule algébriquement le terme $O(h^2)$ :

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

Son terme principal de troncature tombe à $-\frac{1}{480} f^{(5)}(x) h^4 = O(h^4)$. Comme l'erreur totale équilibre la troncature face à l'annulation d'arrondi IEEE 754 `f64` ($\varepsilon_{\text{mach}} / h$ avec $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), l'ordre supérieur autorise un pas $h$ **plus grand** et numériquement plus stable :

$$
E_{\text{Central}}(h) \approx C_2 h^2 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}
$$

$$
E_{\text{Richardson}}(h) \approx C_4 h^4 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}
$$

:::compare
@col bad `Forward1st` / `Central2nd` à pas serré
- `Forward1st` souffre d'un biais de troncature $O(h)$ et exige un tout petit `h` (`1e-6`), amplifiant l'erreur d'annulation.
- `Central2nd` réduit le biais à $O(h^2)$, mais réduire `h` près de `1e-6` perd ~6 chiffres de précision `f64` à cause du bruit de soustraction.
- Calculer des différences finies complètes coordonnée par coordonnée coûte $O(n)$ passes forward et bloque sur les couches larges.

@col good `Richardson4th` + contrôles adjoints sans matrice
- Annule l'erreur $O(h^2)$ en 4 évaluations symétriques, atteignant une précision $O(h^4)$ avec un `default_eps = 1e-3` sûr.
- Conserve trois ordres de grandeur de marge vis-à-vis de l'annulation catastrophique IEEE 754.
- S'associe à `check_adjoint_vjp_jvp` (`16` sondes `PhiloxRng`) pour valider des jacobiennes complètes en $O(1)$ appels par sonde.
:::

---

## 3. Contrôles d'adjoint, de symétrie hessienne et de déterminisme

Les différences finies coordonnée par coordonnée établissent une référence exacte pour les petits vecteurs de test. Pour les couches de haute dimension, `GradientChecker` vérifie directement la dualité des opérateurs linéaires sans matérialiser la jacobienne.

:::steps
#### 1. Vérifier les gradients scalaires/vectoriels avec `Richardson4th`
Appelez `GradientChecker::default()`, qui utilise `FiniteDiffMethod::Richardson4th`, `eps = 1e-3`, `rtol = 1e-4` et `atol = 1e-5`. Chaque élément réussit lorsque $|a - n| \le \text{atol} + \text{rtol} \cdot |n|$.

#### 2. Vérifier la cohérence adjointe JVP/VJP en $O(1)$ par sonde
`check_adjoint_vjp_jvp` échantillonne des paires gaussiennes déterministes $(v_k, u_k)$ depuis `PhiloxRng::from_seed(seed, RngDomain::TELEMETRY).fork(ADJOINT_PROBE_TAG)`. Il compare `kahan_dot(&jv, &u)` à `kahan_dot(&v, &jtu)` sur `adjoint_probes` (par défaut `16`).

#### 3. Confirmer la symétrie du second ordre et l'exactitude HVP
`check_hessian_symmetry` vérifie $\langle u_k, H v_k \rangle = \langle v_k, H u_k \rangle$ via `HESSIAN_SYM_PROBE_TAG`. `check_gradgrad` valide les produits hessienne-vecteur directionnels par rapport aux différences finies.

#### 4. Imposer le déterminisme binaire et la finitude
`check_determinism_and_finiteness` répète l'évaluation `determinism_trials` fois (par défaut `4`), comparant les représentations brutes `f64::to_bits` tout en comptant les sorties non finies et sous-normales.
:::

---

## 4. Valeurs singulières `JacobianLens` et détection précoce d'instabilité

Un gradient exact peut malgré tout échouer à entraîner si la jacobienne de la couche contracte ou amplifie exponentiellement les signaux avec la profondeur. `JacobianLens` inspecte le spectre singulier $\{\sigma_i\}$ de chaque jacobienne de couche $J \in \mathbb{R}^{\text{out\_dim} \times \text{in\_dim}}$.

Lorsque `in_dim.min(out_dim) <= 32` (`EXACT_AUTO_MIN_DIM_THRESHOLD`), il matérialise $J$ via `exact_jacobian_from_jvp` (si `in_dim <= out_dim`) ou `exact_jacobian_from_vjp`, puis résout la plus petite matrice de Gram ($J^\top J$ ou $J J^\top$) avec un solveur propre cyclique de Jacobi en Rust pur (jusqu'à `128` balayages).

Pour les couches plus larges, il bascule sur l'estimation sans matrice : des sondes de Hutchinson Rademacher `PhiloxRng` (`hutchinson_probes = 32`) estiment $\|J\|_F^2$, tandis qu'une itération de sous-espace Gram-Schmidt modifié en deux passes (`power_iters = 32`, `top_k = 8`, sur-échantillonnage `2`) avec Rayleigh-Ritz extrait les valeurs singulières dominantes.

À partir de ces valeurs, `JacobianLens` signale trois modes de défaillance avant même le début de l'entraînement :

- **Évanescence (vanishing)** : $\sigma_{\max} < 10^{-3}$ ou gain singulier quadratique moyen $\chi_1 = \|J\|_F^2 / \text{in\_dim} < 10^{-3}$.
- **Explosion (exploding)** : $\sigma_{\max} > 10^2$ ou croissance rapide du gain logarithmique cumulé $\sum \ln \sigma_{\max}$.
- **Effondrement de rang** : rang stable normalisé $(\|J\|_F^2 / \sigma_{\max}^2) / \min(\text{in\_dim}, \text{out\_dim}) < 0.15$.

---

## 5. Référence des schémas, seuils et symboles

:::details Schémas `GradientChecker` et valeurs par défaut `JacobianLens`
| Composant / Méthode | Formule ou règle | Paramètre par défaut |
| :--- | :--- | :--- |
| `FiniteDiffMethod::Forward1st` | $(f(x + h e_i) - f(x)) / h$, erreur $O(h)$ | `default_eps = 1e-6` |
| `FiniteDiffMethod::Central2nd` | $(f(x + h e_i) - f(x - h e_i)) / (2h)$, erreur $O(h^2)$ | `default_eps = 1e-4` |
| `FiniteDiffMethod::Richardson4th` | $(-f(x+h) + 8f(x+h/2) - 8f(x-h/2) + f(x-h)) / (6h)$, erreur $O(h^4)$ | `default_eps = 1e-3` (par défaut) |
| Tolérance élémentaire | $\|a - n\| \le \text{atol} + \text{rtol} \cdot \|n\|$ | `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$ (`kahan_dot`) | `adjoint_probes = 16`, `seed = 0x6AAD_C4EC` |
| `check_determinism_and_finiteness` | `f64::to_bits` exact, NaN/Inf, contrôle sous-normal | `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | Bascule SVD Gram Jacobi exacte vs sans matrice | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| Itération de sous-espace sans matrice | Hutchinson $\|J\|_F^2$ + MGS 2 passes + Rayleigh-Ritz | `power_iters = 32`, `top_k = 8`, `hutchinson_probes = 32` |
| `vanishing_threshold` | `sigma_max < t \|\| chi_1 < t` | `1e-3` |
| `exploding_threshold` | `sigma_max > t` | `1e2` |
| `ill_conditioned_threshold` | Conditionnement $\kappa = \sigma_{\max} / \sigma_{\min}$ | `1e4` |
| `rank_collapse_ratio` | `stable_rank / min(in_dim, out_dim) < r` | `0.15` |
| Rang effectif de Shannon | $\exp(-\sum_i p_i \ln p_i)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | Toujours rapporté |
:::
