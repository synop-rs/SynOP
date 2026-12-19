# 06 — Suite de diagnostics avancés (`synop-inspect`)

Les bogues numériques silencieux — règles de rétropropagation personnalisées erronées, jacobiens de couches explosifs ou évanescents, pics de gradients, saturation FP8 E4M3, sous-dépassement dénormal BF16 ou réductions atomiques non déterministes — gaspillent des jours de calcul sur cluster avant qu'une courbe de perte n'explose visiblement.

La **Suite de diagnostics avancés SynOP** (`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **0 crate externe**, sondes déterministes `PhiloxRng` L0) offre aux ingénieurs ML une introspection mathématiquement rigoureuse en temps réel sur **les 6 langages** (Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP et Java 23 Panama FFM / KMP).

---

## 1. Vue d'ensemble architecturale

```mermaid
flowchart TD
    M["Modèle / Op personnalisé / Pas d'entraînement"] --> JL["JacobianLens<br/>SVD Jacobi exacte &amp; sans matrice<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>Direct 1er / Centré 2e /<br/>Richardson 4e / Adjoint O(1) /<br/>Symétrie hessienne / Déterminisme"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Spectrale/StableRank<br/>Marges FP8 &amp; BF16<br/>Ratio mise à jour/poids &amp; pics Welford"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["JSON RFC 8259"]
    DS --> MD["Rapport Markdown"]
    DS --> HTML["HTML SVG interactif autonome<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(Hook d'entraîneur Framework)"]
```

Chaque module de diagnostic réside strictement en **Couche 3b** sans aucune dépendance ascendante envers `synop-model` et sans dépendance externe BLAS/LAPACK, ce qui vous permet d'exécuter exactement le même vérificateur mathématique dans un test unitaire de noyau CUDA personnalisé, une boucle de pré-entraînement PyTorch/SynOP, un runtime Unreal Engine C++20 ou une porte CI de pull request.

---

## 2. `JacobianLens` — Géométrie spectrale et isométrie dynamique

Pour une couche $f: \mathbb{R}^{n} \to \mathbb{R}^{m}$, l'application linéaire locale $J = \frac{\partial f(x)}{\partial x} \in \mathbb{R}^{m \times n}$ gouverne à la fois la propagation directe du signal et le flux inverse des gradients. `JacobianLens` prend automatiquement en charge deux régimes (dans `analyze_dynamical_isometry`, les couches avec $\min(m, n) \le 32$ emploient la SVD exacte ; les couches plus grandes basculent de manière transparente vers le sondage sans matrice) :

### SVD Jacobi exacte vs Sondage randomisé sans matrice

| Mode | Algorithme et coût | Formules | Quand l'utiliser |
| :--- | :--- | :--- | :--- |
| **Matérialisation exacte + SVD Jacobi cyclique** | Matérialise $J$ via `exact_jacobian_from_jvp` ($n$ appels JVP), `exact_jacobian_from_vjp` ($m$ appels VJP) ou différences finies centrées d'ordre 2 (`exact_jacobian_from_fd`). Exécute un solveur propre cyclique de Jacobi `f64` en Rust pur (jusqu'à 128 balayages) sur la plus petite matrice de Gram ($J^\top J$ si $n \le m$, sinon $J J^\top$). Coût : mémoire $O(mn)$, SVD $O(\min(m,n)^3)$. | $\sigma_i = \sqrt{\lambda_i(J^\top J)}$ exact à la précision machine | Opérateurs petits/moyens, activations personnalisées, tests unitaires, couches avec $\min(m,n) \le 32$ |
| **Hutchinson sans matrice + Rayleigh-Ritz sur sous-espace** | Ne matérialise jamais $J$. Combine `hutchinson_probes` (par défaut `32`) sondes de Rademacher déterministes `PhiloxRng` $z_r \in \{-1, +1\}^n$ avec une itération de sous-espace Gram-Schmidt modifié à deux passes (`power_iters=32`, `top_k=8`, suréchantillonnage `+2`) + projection de Rayleigh-Ritz. Coût : $O(P + \text{iters} \cdot (k + 2))$ appels JVP/VJP, mémoire $O((m+n)k)$. | $\widehat{\|J\|_F^2} = \frac{1}{P}\sum_{r=1}^{P} \|J z_r\|_2^2$ (exact sur matrices diagonales !), top-$k$ valeurs singulières $\hat{\sigma}_1 \ge \dots \ge \hat{\sigma}_k$ via Rayleigh-Ritz sur $J^\top J$ | Blocs d'attention haute dimension, MLP, ResBlocks, UNets de diffusion ($d \ge 256$) |

### Comment lire `JacobianSpectrumReport`, l'isométrie dynamique et les cartes de sensibilité

| Champ / Métrique | Formule | Plage saine et interprétation |
| :--- | :--- | :--- |
| `sigma_max` ($\sigma_{\max}$) | $\|J\|_2 = \max_{\|v\|_2=1} \|Jv\|_2$ | Proche de $1.0$ par bloc ; `< vanishing_threshold` (`1e-3`) signale un gain évanescent, `> exploding_threshold` (`1e2`) signale un gain explosif |
| `sigma_min` ($\sigma_{\min}$) | Plus petite valeur singulière de $J$ | Proche de `0` implique un noyau nul / perte d'information le long de certaines directions d'entrée |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10` idéal ; `> ill_conditioned_threshold` (`1e4`) ralentit considérablement les optimiseurs du premier ordre |
| `mean_squared_gain_chi1` ($\chi_1$) | $\|J\|_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | **Cible d'isométrie dynamique** : $\chi_1 \approx 1.0$ préserve la variance des activations et gradients à travers la profondeur |
| `stable_rank` | $\|J\|_F^2 / \sigma_{\max}^2 \in [1, \min(m, n)]$ | Indicateur continu du rang numérique ; chute vers `1.0` lors d'un effondrement de représentation (`rank_collapse_ratio = 0.15`) |
| `effective_rank` | $\exp\!\big(-\sum_i p_i \ln p_i\big)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | Entropie de Shannon du spectre singulier au carré ; mesure l'uniformité d'utilisation de la capacité |
| `cumulative_log_gain` | $\sum_{\ell=0}^{L} \ln \sigma_{\max}^{(\ell)}$ | Dans `DynamicalIsometryProfile` : reste proche de `0` pour des piles isométriques ; identifie `worst_vanishing_layer`, `worst_exploding_layer` et `worst_rank_collapse_layer` |
| `SensitivityMap` | Normes de colonnes $\|J_{\cdot, j}\|_2$, normes de lignes $\|J_{i, \cdot}\|_2$ | `sensitivity_from_matrix` classe `top_influential_inputs` pour exposer les caractéristiques raccourcis ou les canaux de sortie morts |

### Valeurs par défaut de `JacobianLensConfig` et guide pratique

| Paramètre | Défaut | Rôle |
| :--- | :--- | :--- |
| `power_iters` | `32` | Balayages d'itération de sous-espace sur $J^\top J$ (montez à `48–64` lorsque les plus grandes valeurs singulières sont très resserrées) |
| `top_k` | `8` | Nombre de valeurs singulières supérieures extraites en mode sans matrice (suréchantillonné en interne de `+2`) |
| `hutchinson_probes` | `32` | Sondes de Rademacher déterministes `PhiloxRng` pour $\widehat{\|J\|_F^2}$ (montez à `64–128` pour réduire la variance de $\chi_1$) |
| `seed` | `0x51A0_7AC0` | Graine Philox L0 reproductible afin que des instantanés diagnostiques répétés soient identiques au bit près |
| `vanishing_threshold` | `1e-3` | Signale les couches avec $\sigma_{\max} < 10^{-3}$ dans `DynamicalIsometryProfile` et `DiagnosticsSuite` |
| `exploding_threshold` | `1e2` | Signale les couches avec $\sigma_{\max} > 10^2$ comme gain explosif |
| `ill_conditioned_threshold` | `1e4` | Signale les couches avec $\kappa = \sigma_{\max} / \sigma_{\min} > 10^4$ |
| `rank_collapse_ratio` | `0.15` | Signale les couches où $\text{stable\_rank} / \min(m, n) < 0.15$ |

**Règle empirique pour les piles profondes (32–128 couches Transformer) :**
Exécutez `analyze_dynamical_isometry` à l'initialisation (pas 0) et après le préchauffage (pas 500). Dans un réseau résiduel isométrique, le `log_sigma_max` de chaque bloc reste proche de `0.0` (disons $[-0.1, +0.15]$) afin que `total_log_gain` demeure borné au lieu de dériver vers $\pm 30$ (ce qui correspond à un facteur d'échelle de gradient $e^{\pm 30} \approx 10^{\pm 13}$ !). Utilisez `sensitivity_from_matrix` sur les petites têtes de routage/portage pour vérifier qu'aucune coordonnée d'entrée isolée ne domine la variance de sortie.

```python
from synop.inspect import JacobianLens

lens = JacobianLens(power_iters=40, top_k=4, hutchinson_probes=64, seed=42)
profile = lens.analyze_dynamical_isometry([
    ("embed", 4, 4, lambda v: [1.0 * x for x in v], lambda u: [1.0 * y for y in u]),
    ("bottleneck", 4, 4, lambda v: [1e-4 * x for x in v], lambda u: [1e-4 * y for y in u]),
    ("mlp_block", 4, 4, lambda v: [250.0 * x for x in v], lambda u: [250.0 * y for y in u]),
    ("lm_head", 4, 4, lambda v: [0.95 * x for x in v], lambda u: [0.95 * y for y in u]),
])
assert profile["worst_vanishing_layer"] == 1  # bottleneck
assert profile["worst_exploding_layer"] == 2  # mlp_block

# Pinpoint which input dimensions drive output changes:
sens = JacobianLens.sensitivity_from_matrix([1.0, 0.0, 3.0, 0.0, 2.0, 4.0], out_dim=2, in_dim=3, top_k=2)
print("Top influential input indices:", sens["top_influential_inputs"])  # [(2, 5.0), (1, 2.0)]
```

---

## 3. `GradientChecker` — Vérification numérique et adjointe en 4 modes

Une erreur subtile de signe, un facteur manquant de la règle de dérivation en chaîne ou une mauvaise foulée de réduction dans un noyau arrière personnalisé peut dégrader discrètement la qualité du modèle sans provoquer de plantage. `GradientChecker` vérifie les gradients scalaires (`check_scalar_grad`), les jacobiens complets (`check_jacobian`), les adjoints sans matrice (`check_adjoint_vjp_jvp`), les HVP du second ordre (`check_hessian_symmetry`, `check_gradgrad`) et le déterminisme binaire (`check_determinism`).

### Dérivation complète et comparaison des 4 modes de vérification

1. **`Forward1st`** — Erreur de troncature $O(h)$ (par défaut `eps = 1e-6`) :
   $$D_f(h) = \frac{f(x + h e_i) - f(x)}{h} = f'(x_i) + \frac{h}{2} f''(x_i) + O(h^2)$$
   Requiert $n + 1$ évaluations directes. Vérification rapide, mais incapable de distinguer des bogues subtils de $10^{-5}$ de l'erreur de troncature.

2. **`Central2nd`** — Erreur de troncature $O(h^2)$ (par défaut `eps = 1e-4`) :
   $$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$
   Requiert $2n$ évaluations directes. Les perturbations symétriques annulent tous les termes pairs de Taylor ($f''$, $f^{(4)}$, $\dots$).

3. **`Richardson4th` (par défaut)** — Erreur de troncature $O(h^4)$ (par défaut `eps = 1e-3`) :
   En appliquant un pas d'extrapolation de Richardson pour annuler le terme $O(h^2)$ dans $D_c(h)$ et $D_c(h/2)$ :
   $$D_R(h) = \frac{4\, D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$
   Requiert $4n$ évaluations et élimine à la fois les erreurs $O(h^2)$ et $O(h^3)$ !

   > **Pourquoi `h = 1e-4 .. 1e-3` surpasse `h = 1e-7` en IEEE-754 `f64` :**
   > L'erreur numérique totale est la somme de l'**erreur de troncature** et de l'**erreur d'arrondi par annulation flottante** :
   > $$E_{\text{total}}(h) \approx C_{\text{trunc}}\, h^p + C_{\text{round}}\, \frac{\epsilon_{\text{mach}}}{h}, \qquad \epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$$
   > Minimiser $E_{\text{total}}(h)$ donne $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$. Pour `Central2nd` ($p=2$), $h^* \approx 6 \times 10^{-6}$ (meilleure précision $\sim 10^{-11}$) ; pour `Richardson4th` ($p=4$), $h^* \approx 7 \times 10^{-4}$ (meilleure précision **$\sim 10^{-13}$** !). Choisir $h = 10^{-7}$ perd 7 chiffres par annulation catastrophique dans $f(x+h) - f(x-h)$ sans rien gagner d'un $h^4$ plus petit. Utilisez `Richardson4th` avec `eps=1e-4..1e-3` dès que vous vérifiez des opérateurs à forte courbure tels que Softmax, LogSumExp, RMSNorm, RoPE ou les log-probs SDE.

4. **Test adjoint VJP–JVP sans matrice en `O(1)`** (`check_adjoint_vjp_jvp`) :
   Les différences finies croissent en $O(n)$ passes directes — inutilisables sur un noyau d'attention ou MoE à 10M paramètres. Par définition de la transposée, pour **tout** vecteur tangent d'entrée aléatoire $v \in \mathbb{R}^n$ et cotangent de sortie $u \in \mathbb{R}^m$ :
   $$\langle \mathrm{JVP}(v),\; u \rangle = \langle J v,\; u \rangle \stackrel{?}{=} \langle v,\; J^\top u \rangle = \langle v,\; \mathrm{VJP}(u) \rangle$$
   Exécuter `adjoint_probes = 16` paires déterministes `PhiloxRng` vérifie un noyau personnalisé de taille arbitraire en **$O(1)$ appels avant + arrière** jusqu'à l'epsilon machine flottant !

### Référence rapide de sélection de mode

| Mode | Appels avant/arrière | Erreur de troncature | `eps` par défaut | Meilleur cas d'usage |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ avant | $O(h)$ | `1e-6` | Test fumigène rapide en prototypage |
| `Central2nd` | $2n$ avant | $O(h^2)$ | `1e-4` | `gradcheck` standard sur petits/moyens opérateurs |
| `Richardson4th` | $4n$ avant | **$O(h^4)$** | `1e-3` | Vérification haute précision d'opérateurs courbes (Softmax, RMSNorm, RoPE, SDE) |
| `check_adjoint_vjp_jvp` | $16$ JVP + $16$ VJP | $\epsilon$ machine | N/A | Couches à l'échelle production ($10^5\text{–}10^8$ params) en temps $O(1)$ |

### Tolérances réussite/échec et contrôles second ordre / déterminisme

- **Critère de réussite élément par élément** : $|a_i - n_i| \le \text{atol} + \text{rtol} \cdot |n_i|$ (défauts `rtol = 1e-4`, `atol = 1e-5`), rapportant `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst` et `non_finite_count`.
- **Symétrie hessienne (`check_hessian_symmetry`)** : Sonde $u^\top (H v) \stackrel{?}{=} v^\top (H u)$ via `adjoint_probes` paires aléatoires à l'aide d'une fermeture HVP. Détecte immédiatement les règles défectueuses de double rétropropagation / second ordre.
- **Gradient de gradient (`check_gradgrad`)** : Vérifie un produit Hessienne-vecteur directionnel analytique $H(x)v$ contre les différences finies de $\nabla f(x + t v)$ selon la direction $v$ avec le schéma configuré (`Forward1st` / `Central2nd` / `Richardson4th`).
- **Déterminisme au bit près (`check_determinism`)** : Invoque `eval_fn` `determinism_trials = 4` fois et compare les motifs de bits bruts IEEE-754 (`f64::to_bits`), rapportant `bitwise_deterministic`, `max_drift`, `non_finite_count` et `subnormal_count` — révélant les réductions GPU `atomicAdd` non déterministes ou tampons non initialisés.

```python
from synop.inspect import GradientChecker

gc = GradientChecker(method="richardson4th", eps=1e-3, rtol=1e-6, atol=1e-8)

# Second-order checks: Hessian symmetry + directional HVP (gradgradcheck)
# For f(x) = 0.5 * (2*x0^2 + 2*x0*x1 + 5*x1^2), H = [[2, 1], [1, 5]]
h_sym = gc.check_hessian_symmetry(dim=2, hvp_fn=lambda v: [2.0 * v[0] + v[1], v[0] + 5.0 * v[1]])
assert h_sym["passed"]

gg = gc.check_gradgrad(
    x=[0.4, -0.7], v=[1.0, -0.5],
    analytic_hvp=[2.0 * 1.0 + (-0.5), 1.0 + 5.0 * (-0.5)],
    grad_fn=lambda pt: [2.0 * pt[0] + pt[1], pt[0] + 5.0 * pt[1]],
)
assert gg["passed"]

# Bitwise determinism & subnormal audit
det = gc.check_determinism(eval_fn=lambda: [0.125, -2.5, 1.0])
assert det["bitwise_deterministic"] and det["non_finite_count"] == 0
```

---

## 4. `NormChecker` — Multi-normes, marges de précision et alertes de pics Welford

`NormChecker` (`crates/synop-inspect/src/norm_checker.rs`) inspecte poids, gradients, activations et mises à jour d'optimiseur à chaque pas d'entraînement en mémoire $O(1)$ par couche.

### Métriques sur tenseur unique (`TensorNormMetrics` via `compute_tensor_norms`)

| Métrique | Définition mathématique | Objectif diagnostique |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm` | $\sum |x_i|$, $\sqrt{\sum x_i^2}$, $\max |x_i|$ | Énergie globale, parcimonie vs magnitude dense, valeur extrême |
| `rms_norm` | $\sqrt{\frac{1}{N} \sum x_i^2}$ | Échelle normalisée par la dimension, comparable entre couches de largeurs différentes |
| `crest_factor` | $L_\infty / \max(\text{RMS}, \epsilon)$ | Caractère pointu des valeurs aberrantes ; avertit à `15.0`, critique à `50.0` (prédit saturation de quantification et explosion de logits d'attention) |
| `zero_fraction` | $\frac{1}{N} \sum \mathbb{1}[x_i = 0]$ | Détecteur de ReLU morts / LoRA effondré / canaux masqués (`dead_fraction_warn = 0.5`) |
| `subnormal_fraction` | Fraction de dénormalisés IEEE-754 `f32` | Détecte la perte de précision et les pièges de performance sur chemins lents CPU/GPU |
| `nan_count`, `pos_inf_count`, `neg_inf_count` | Comptes exacts non finis (`has_non_finite`) | Constat `Critical` immédiat sans interrompre la génération du résumé |
| `fp8_e4m3_headroom_db` | $20 \log_{10}\!\big(\frac{448.0}{\max(L_\infty, \epsilon)}\big)$ | Marge en dB sous `FP8_E4M3_MAX_FINITE = 448.0` ; **négatif = débordement/saturation FP8 !** |
| `bf16_min_normal_margin` | $\log_{10}\!\big(\frac{\min_{x_i \neq 0}|x_i|}{2^{-126}}\big)$ | Décades au-dessus de `BF16_MIN_NORMAL = f32::MIN_POSITIVE` ; **négatif = risque de sous-dépassement BF16 !** |
| `spectral_norm` & `stable_rank` | $\sigma_{\max}(W)$ (20 itérations de puissance) & $\|W\|_F^2 / \sigma_{\max}^2$ | Calculé dès que `matrix_shape = (rows, cols)` est fourni ; suit l'effondrement de rang des poids et la croissance de Lipschitz |

### Ratios par couche au pas, flux et pics Welford en ligne d'ordre 4 (`observe_step`)

Lorsque vous transmettez des couches ordonnées (`weights`, et en option `grads`, `activations`, `updates`, `weight_shape`) à `observe_step(step, layers, grad_clip_threshold)` :

1. **Ratio Gradient / Poids** ($\|\nabla W\|_2 / \|W\|_2$) : Avertit à `grad_weight_ratio_warn = 1.0`, critique à `grad_weight_ratio_critical = 10.0`.
2. **Ratio Mise à jour / Poids** ($\|\Delta W\|_2 / \|W\|_2$) : Indicateur classique de stabilité Karpathy/DeepMind — **la zone saine se situe typiquement entre $10^{-4}\text{ et }10^{-2}$**. `NormCheckerConfig` alerte en dessous de `update_weight_ratio_min = 1e-5` (couche figée/sous-avancée), avertit au-dessus de `update_weight_ratio_max = 1e-2` et marque critique au-dessus de `update_weight_ratio_critical = 1e-1` (taille de pas dépassant l'échelle des paramètres).
3. **Ratio de flux de gradient entre couches adjacentes** (`LayerFlowRatio`) : Calcule $\|\nabla_{\text{from}}\|_2 / \max(\|\nabla_{\text{to}}\|_2, \epsilon)$ entre couches consécutives à gradients finis, alertant hors de `[layer_flow_ratio_min = 1e-2, layer_flow_ratio_max = 1e2]` (et `Critical` hors de `[1e-3, 1e3]`) — aux côtés du suivi optionnel `activation_norms` pour repérer toute atténuation avant/arrière.
4. **Détection en ligne de pics Welford** : Maintient par `path_id` un état `OnlineWelfordState` d'ordre 4 calculant moyenne et variance en continu sur la norme $L_2$ du gradient de chaque couche. Après préchauffage, tout pas tel que $|g_t - \mu| / \sigma > \text{z\_score\_spike\_threshold}$ (défaut `4.0` dans `NormChecker`, `4.5` dans `DiagnosticsCallback`) émet un constat `Warn` avec le `grad_norm_z_score` exact.
5. **Suivi de saturation d'écrêtage** : Enregistre `clip_saturated` par couche ainsi que `clip_saturation_rate` / `global_clip_saturation_rate()` au fil des pas — une saturation soutenue `> 50%` signifie que votre taux d'apprentissage ou votre mise à l'échelle de perte lutte contre l'écrêteur de gradients à chaque pas.

### Synthèse des seuils `NormCheckerConfig`

| Champ Config | Défaut | Déclencheur de sévérité |
| :--- | :--- | :--- |
| `update_weight_ratio_min` / `_max` / `_critical` | `1e-5` / `1e-2` / `1e-1` | `Warn` hors de `[1e-5, 1e-2]` ; `Critical` au-dessus de `1e-1` |
| `grad_weight_ratio_warn` / `_critical` | `1.0` / `10.0` | `Warn` au-dessus de `1.0` ; `Critical` au-dessus de `10.0` |
| `crest_factor_warn` / `_critical` | `15.0` / `50.0` | `Warn` au-dessus de `15.0` ; `Critical` au-dessus de `50.0` |
| `layer_flow_ratio_min` / `_max` | `1e-2` / `1e2` | `Warn` hors de `[1e-2, 1e2]` ; `Critical` hors de `[1e-3, 1e3]` |
| `dead_fraction_warn` | `0.5` | `Warn` lorsque la fraction exactement nulle dépasse `50%` |
| `z_score_spike_threshold` | `4.0` | `Warn` lorsque le z-score Welford $L_2$ du gradient par couche dépasse `4.0σ` |
| `spectral_power_iters` / `eps` | `20` / `1e-12` | Contrôle la précision de $\sigma_{\max}$ 2D et le plancher de sûreté contre la division par zéro |

```python
from synop.inspect import NormChecker

nc = NormChecker(z_score_spike_threshold=4.0)
for step in range(1, 8):
    scale = 25.0 if step == 7 else 1.0  # simulate a sudden step-7 gradient spike
    rep = nc.observe_step(
        step=step,
        layers=[
            {"path_id": 0, "layer_name": "attn.q_proj", "weights": [0.5, -0.3, 0.2, 0.4],
             "weight_shape": (2, 2), "grads": [0.02 * scale, -0.01 * scale, 0.01 * scale, 0.02 * scale]},
            {"path_id": 1, "layer_name": "mlp.down", "weights": [0.4, 0.1, -0.5, 0.3],
             "weight_shape": (2, 2), "grads": [0.01, -0.02, 0.01, -0.01]},
        ],
        grad_clip_threshold=1.0,
    )
print("Step 7 findings:", rep["findings"])
print("Adjacent flow ratios:", rep["flow_ratios"])
print("Global clip saturation rate:", nc.global_clip_saturation_rate())
```

---

## 5. `DiagnosticsSuite` et `DiagnosticsCallback`

`DiagnosticsSuite` unifie les sorties de `NormChecker`, `JacobianLens` et `GradientChecker` en un unique `DiagnosticsSnapshot` muni d'**exportateurs sans dépendance** :

- **JSON RFC 8259 (`to_json()` / `export_json()`)** : JSON strictement conforme — les flottants non finis (`NaN`, `±Inf`) sont sérialisés en `null` tandis que les compteurs entiers exacts `nan_count` / `pos_inf_count` restent intacts. Idéal pour les portes de non-régression CI :
  ```json
  {
    "step": 100,
    "model_name": "transformer_7b",
    "summary": {
      "critical_count": 0, "warn_count": 1, "info_count": 0, "has_critical": false,
      "norm_layer_count": 32, "jacobian_layer_count": 8,
      "grad_check_count": 2, "grad_check_passed_count": 2
    },
    "norm_report": { "step": 100, "global_param_l2": 42.1, "global_grad_l2": 0.85, "layers": [], "flow_ratios": [] },
    "jacobian_layers": [],
    "grad_checks": [],
    "findings": []
  }
  ```
- **Markdown GitHub-Flavored (`to_markdown()` / `export_markdown()`)** : Prêt à coller dans les commentaires de PR, journaux d'expériences ou résumés Slack/GitHub Actions.
- **HTML SVG interactif autonome (`to_html()` / `export_html()` + `_repr_html_()` Python)** : Zéro lien JS externe ou CDN — s'ouvre hors ligne dans tout navigateur et s'affiche automatiquement en ligne dans les notebooks Jupyter !
- **`DiagnosticsCallback` (`synop-framework`)** : Se branche directement sur tout entraîneur de couche 6 (`SftTrainer`, `GrpoTrainer`, `PpoTrainer`, `DpoTrainer`, `EnvPpoTrainer`, etc.). Configurez `DiagnosticsCallbackConfig { model_name, every_n_steps, max_history, spike_z_threshold, stop_on_critical }`, ou attachez `DiagnosticsCallback::with_probe(cfg, probe_fn)` pour injecter des instantanés complets `JacobianLens` / `NormChecker` tous les $N$ pas.
- **Modèle de porte CI automatisée** : Analysez `to_json()` à l'issue d'un test fumigène de 10 pas et faites échouer le pipeline si `summary.has_critical == true` ou `summary.grad_check_passed_count < summary.grad_check_count` — interceptant les noyaux personnalisés défectueux, les NaN ou les débordements FP8 *avant* de lancer un entraînement multi-nœuds.

---

## 6. Exemples complets exécutables dans les 6 langages

### 1. Python (`synop.inspect`)
```python
import json, math
from synop.inspect import JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite

# 1. Richardson 4th-order gradient check + O(1) VJP-JVP adjoint test
gc = GradientChecker(method="richardson4th", eps=1e-3, rtol=1e-6, atol=1e-8)
g_rep = gc.check_scalar_grad(
    x=[0.5, -1.2, 0.8],
    analytic_grad=[3.0 * v * v for v in [0.5, -1.2, 0.8]],
    f=lambda x: sum(v * v * v for v in x),
)
assert g_rep["passed"] and g_rep["max_rel_err"] < 1e-9

adj = gc.check_adjoint_vjp_jvp(
    in_dim=3, out_dim=2,
    jvp_fn=lambda v: [2.0 * v[0] - v[1], v[1] + 3.0 * v[2]],
    vjp_fn=lambda u: [2.0 * u[0], -u[0] + u[1], 3.0 * u[1]],
)
assert adj["passed"]

# 2. Exact Jacobian SVD + matrix-free spectral analysis
spec = JacobianLens.analyze_exact_matrix([3.0, 0.0, 4.0, 0.0, 0.0, 2.0], out_dim=3, in_dim=2)
assert math.isclose(spec["sigma_max"], 5.0, rel_tol=1e-12)

# 3. NormChecker standalone + DiagnosticsSuite unified dashboard (renders inline in Jupyter!)
nc = NormChecker()
t_norms = nc.compute_tensor_norms([0.1, -0.4, 1.2, 0.8], matrix_shape=(2, 2))
print("FP8 headroom (dB):", t_norms["fp8_e4m3_headroom_db"], "spectral:", t_norms["spectral_norm"])

suite = DiagnosticsSuite(model_name="demo_mlp")
suite.observe_layer(step=1, path_id=0, layer_name="fc1", weights=[0.1, -0.4, 1.2, 0.8],
                    shape=(2, 2), grads=[0.01, -0.02, 0.03, 0.01], updates=[1e-4, -2e-4, 3e-4, 1e-4])
suite.record_jacobian(path_id=0, layer_name="fc1", spectrum_dict=spec)
suite.record_grad_check(path_id=0, name="cubic_loss", report_dict=g_rep)
assert not suite.has_critical
payload = json.loads(suite.to_json())
html = suite.to_html()  # also returned by suite._repr_html_() in Jupyter
```

### 2. Rust (`synop_inspect` + `DiagnosticsCallback`)
```rust
use std::sync::Arc;
use synop_framework::{DiagnosticsCallback, DiagnosticsCallbackConfig};
use synop_inspect::{
    DiagnosticsSnapshot, FiniteDiffMethod, GradCheckConfig, GradientChecker,
    JacobianLens, JacobianLensConfig, LayerNormInput, NormChecker, NormCheckerConfig,
};

let gc = GradientChecker::new(GradCheckConfig::for_method(FiniteDiffMethod::Richardson4th));
let rep = gc.check_scalar_grad(&[0.5, -1.2], &[0.75, 4.32], |x| Ok(x.iter().map(|v| v * v * v).sum()))?;
assert!(rep.passed);

let spec = JacobianLens::analyze_exact_matrix(&[3.0, 0.0, 4.0, 0.0, 0.0, 2.0], 3, 2)?;
let mut nc = NormChecker::new(NormCheckerConfig::default())?;
let norm_rep = nc.observe_step(1, &[LayerNormInput::new(0, "fc1", &[0.1, -0.4, 1.2, 0.8])
    .with_weight_shape(2, 2).with_grads(&[0.01, -0.02, 0.03, 0.01])], Some(1.0))?;

let snap = DiagnosticsSnapshot::new(1, "demo_mlp").with_norm_report(norm_rep);
let _json = snap.to_json();
let _cb = DiagnosticsCallback::with_probe(DiagnosticsCallbackConfig::default(),
    Arc::new(move |step, _metrics| Some(DiagnosticsSnapshot::new(step as u64, "demo_mlp"))));
```

### 3. TypeScript (`@synop/core` Node-API v9)
```ts
import { JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite } from "@synop/core";

const spec = JacobianLens.analyzeExactMatrix([4.0, 0.0, 0.0, 0.9, 0.0, 1.2], 3, 2);
const gc = new GradientChecker({ method: "richardson4th", eps: 1e-3, rtol: 1e-6, atol: 1e-8 });
const gRep = gc.checkScalarGrad([0.5, -1.2], [0.75, 4.32], (x) => x.reduce((a, v) => a + v ** 3, 0));
const tNorm = new NormChecker().computeTensorNorms([0.1, -0.4, 1.2, 0.8], [2, 2]);

using suite = new DiagnosticsSuite("ts_model");
suite.observeLayer("fc1", [0.1, -0.4, 1.2, 0.8], { shape: [2, 2], grads: [0.01, -0.02, 0.03, 0.01] });
const html: string = suite.toHtml();
```

### 4. C++20 (`synop/diagnostics.hpp`, compatible `-fno-exceptions`)
```cpp
#include "synop/diagnostics.hpp"
using namespace synop::diagnostics;

// 1. 4th-order Richardson gradient check + matrix-free O(1) adjoint check
const double x[2] = {0.5, -1.2}, grad[2] = {0.75, 4.32};
auto gc = grad_check_scalar(x, grad, [](std::span<const double> pt) {
    return pt[0]*pt[0]*pt[0] + pt[1]*pt[1]*pt[1];
}, FiniteDiffMethod::Richardson4th, 1e-3, 1e-6, 1e-8);

auto adj = grad_check_adjoint(
    2, 2,
    [](std::span<const double> v, std::span<double> y) { y[0] = 2.0*v[0]; y[1] = 3.0*v[1]; },
    [](std::span<const double> u, std::span<double> g) { g[0] = 2.0*u[0]; g[1] = 3.0*u[1]; });

if (gc.has_value() && gc->info.passed != 0 && adj.has_value() && adj->passed != 0) {
    auto suite = DiagnosticsSuite::create("cpp_model");
    if (suite.has_value()) {
        const float w[4] = {0.1f, -0.4f, 1.2f, 0.8f};
        const float g[4] = {0.01f, -0.02f, 0.03f, 0.01f};
        (void)suite->observe_layer(1, 0, "fc1", w, 2, 2, g);
        auto json = suite->export_json(); // RFC 8259 JSON, zero C++ exceptions
    }
}
```

### 5. C# / Unity (`SynOP.Inspect`)
```csharp
using SynOP.Inspect;
using SynOP.Safety;

var spec = JacobianLens.AnalyzeExactMatrix(new[] { 3.0, 0.0, 0.0, 0.0, 4.0, 0.0 }, 2, 3).Unwrap();
var gc = GradientChecker.CheckScalarGrad(
    new[] { 0.5, -1.2 }, new[] { 0.75, 4.32 },
    (ReadOnlySpan<double> pt, out double v) => { v = pt[0]*pt[0]*pt[0] + pt[1]*pt[1]*pt[1]; return SynopStatus.Ok; },
    method: FiniteDiffMethod.Richardson4th, eps: 1e-3, rtol: 1e-6, atol: 1e-8).Unwrap();

using var suite = DiagnosticsSuite.Create("unity_policy").Unwrap();
suite.ObserveLayer(
    step: 1, pathId: 0, layerName: "policy_head",
    weights: new[] { 0.1f, -0.4f, 1.2f, 0.8f }, rows: 2, cols: 2,
    grads: new[] { 0.01f, -0.02f, 0.03f, 0.01f }).Unwrap();
string html = suite.ExportHtml().Unwrap();
```

### 6. Java 23 Panama FFM (`rs.synop.diagnostics.Diagnostics`)
```java
import rs.synop.diagnostics.*;
import rs.synop.diagnostics.Diagnostics.*;

JacobianSpectrum spec = JacobianLens.analyzeExactMatrix(
    new double[]{5.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.5}, 3, 3).unwrap();
TensorNormMetrics norms = NormChecker.computeTensorNorms(
    new float[]{0.1f, -0.4f, 1.2f, 0.8f}, 2, 2, 20).unwrap();

try (DiagnosticsSuite suite = DiagnosticsSuite.create("jvm_model").unwrap()) {
    suite.observeLayer(1L, 0, "fc1", new float[]{0.1f, -0.4f, 1.2f, 0.8f}, 2, 2,
        new float[]{0.01f, -0.02f, 0.03f, 0.01f}, null, 1.0).unwrap();
    String json = suite.exportJson().unwrap();
    String html = suite.exportHtml().unwrap();
}
```

---

## 7. Aide-mémoire de triage diagnostique

Utilisez cette carte de référence rapide dès qu'un entraînement stagne, diverge ou produit des gradients inattendus :

| Symptôme observé | Métrique / Outil à vérifier | Cause racine probable | Solution concrète |
| :--- | :--- | :--- | :--- |
| La perte plafonne immédiatement sur un nouvel opérateur personnalisé | `GradientChecker::check_adjoint_vjp_jvp` & `check_scalar_grad` (`Richardson4th`) | Inversion de signe, transposée manquante ou facteur de réduction omis dans le VJP personnalisé | Corrigez la formule arrière jusqu'à ce que `adjoint` passe à l'$\epsilon$ machine et `Richardson4th` à `< 1e-8` |
| Un réseau profond n'entraîne que les couches supérieures ; les premières couches sont figées | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) & `NormChecker::flow_ratios` | $\sigma_{\max} \ll 1$ ou $\chi_1 \ll 1$ dans un goulot d'étranglement ou une branche résiduelle | Passez à une initialisation orthogonale/muP, ajoutez Pre-LN / RMSNorm ou mettez à l'échelle les branches résiduelles par $1/\sqrt{2L}$ |
| `NaN` soudain après des centaines de pas sains | `NormChecker` : `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | Valeur aberrante de logit d'attention ou saturation FP8 E4M3 (`> 448.0`) | Activez QK-Norm / écrêtage doux des logits, appliquez l'égalisation par canal SmoothQuant, ajoutez `VerifiedGrads::clip_and_verify` |
| L'entraînement oscille ; les poids dérivent fortement | `update_to_weight_ratio > 1e-2` (ou `> 1e-1` critique) & `clip_saturation_rate > 0.5` | Taux d'apprentissage trop élevé ou préchauffage AdamW trop court | Réduisez le LR de crête par 2–3×, allongez le warmup, vérifiez que `update_to_weight_ratio` se stabilise dans $10^{-4}\text{–}10^{-2}$ |
| Perte silencieuse de précision en BF16 / précision mixte | `bf16_min_normal_margin < 0` ou hausse de `subnormal_fraction` | Petits gradients / valeurs de perte rabattus en dénormalisés BF16 ou zéro | Activez la mise à l'échelle dynamique de perte `GradScaler` ou conservez les réductions d'accumulateur/log-prob en `f32` |
| Effondrement de représentation / LoRA (faible diversité de sortie) | `stable_rank` / `effective_rank` chutant vers `1.0` ; `zero_fraction > 0.5` | Weight decay trop agressif, unités ReLU mortes ou dominance de gradient de rang 1 | Remplacez ReLU par SiLU/GELU, abaissez le weight decay sur normes/biais, vérifiez `GradConflictAnalyzer` pour détecter des tâches antagonistes |
| Une graine identique produit des courbes de perte différentes d'un run à l'autre | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | `atomicAdd` GPU non déterministe, dropout non initialisé ou condition de course | Activez les noyaux de réduction déterministes et propagez les graines `PhiloxRng` L0 dans tous les opérateurs stochastiques |
| Optimiseur 2e ordre / MAML / méta-gradient diverge | `GradientChecker::check_hessian_symmetry` & `check_gradgrad` | Graphe HVP du second ordre asymétrique ou obsolète (`u^T H v != v^T H u`) | Conservez correctement le graphe de calcul du premier ordre et vérifiez la symétrie HVP à `< 1e-6` avant l'entraînement |
