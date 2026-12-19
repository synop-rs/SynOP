# 06 — Suite de diagnostics avancés (`synop-inspect`)

Les bogues numériques silencieux — règles de rétropropagation personnalisées erronées, jacobiens de couches explosifs ou évanescents, pics de gradients, dépassements FP8 ou noyaux non déterministes — gaspillent des jours de calcul.

La **Suite de diagnostics avancés SynOP** (`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **0 crate externe**) offre aux ingénieurs une introspection mathématiquement rigoureuse en temps réel dans **les 6 langages** (Rust, Python, TypeScript, C99/C++20, C#/Unity, Java 23 / KMP).

---

## 1. Vue d'ensemble de l'architecture

```mermaid
flowchart TD
    M["Modèle / Op personnalisé / Étape d'entraînement"] --> JL["JacobianLens<br/>SVD Jacobi exacte &amp; sans matrice<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>Directe 1er / Centrée 2e /<br/>Richardson 4e / Adjoint O(1) /<br/>Symétrie Hessien / Déterminisme"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Spectral/StableRank<br/>Marge FP8 &amp; BF16<br/>Ratio MAJ/Poids &amp; Pics Welford"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["JSON RFC 8259"]
    DS --> MD["Rapport Markdown"]
    DS --> HTML["HTML SVG interactif autonome<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(Hook d'entraîneur Framework)"]
```

---

## 2. `JacobianLens` — Analyse spectrale et d'isométrie dynamique

Analyse la sensibilité linéaire locale $J = \frac{\partial f(x)}{\partial x}$ pour diagnostiquer la disparition ou l'explosion du signal et le mauvais conditionnement :

- **SVD de Jacobi exacte** : matérialise le jacobien complet par sondage JVP/différences finies pour les couches petites à moyennes et calcule les valeurs singulières exactes $\sigma_1 \ge \dots \ge \sigma_r$, le nombre de conditionnement $\kappa = \sigma_1 / \sigma_r$, la norme de Frobenius, le rang effectif et le rang stable $\|J\|_F^2 / \|J\|_2^2$.
- **Analyse spectrale à grande échelle sans matérialisation de matrice** : pour les couches de grande dimension où former $J$ est irréalisable :
  - **Estimateur de trace de Hutchinson** (sondes de Rademacher/gaussiennes) pour $\|J\|_F^2 = \mathrm{tr}(J^\top J)$
  - **Rayleigh-Ritz / itération de puissance** via fermetures JVP et VJP pour les plus grandes valeurs singulières $\sigma_{\max}$
- **Profil d'isométrie dynamique multicouche** : suit la dispersion des valeurs singulières en profondeur afin de vérifier que la variance du signal reste proche de $1.0$ à travers les piles profondes résiduelles ou d'attention.
- **Carte de sensibilité directionnelle** : identifie quelles coordonnées d'entrée exercent la sensibilité maximale en sortie.

---

## 3. `GradientChecker` — Vérification numérique et adjointe en 4 modes

Vérifie les passes arrière analytiques (`autograd` ou noyaux personnalisés) avec une précision mathématique :

| Mode | Formule / Méthode | Erreur de troncature | Idéal pour |
| :--- | :--- | :--- | :--- |
| **`Forward1st`** | $\frac{f(x + h e_i) - f(x)}{h}$ | $O(h)$ | Vérifications rapides de cohérence |
| **`Central2nd`** | $\frac{f(x + h e_i) - f(x - h e_i)}{2h}$ | $O(h^2)$ | `gradcheck` standard en production |
| **`Richardson4th`** | $\frac{4 D_c(h/2) - D_c(h)}{3}$ | **$O(h^4)$** | Vérification haute précision de noyaux sensibles (Softmax, RMSNorm, RoPE, EDO/EDS) |
| **Test adjoint VJP–JVP en `O(1)`** | $\langle \mathrm{JVP}(v), u \rangle \stackrel{?}{=} \langle v, \mathrm{VJP}(u) \rangle$ | $\epsilon$ machine | **Tenseurs arbitrairement grands** (plus de 1 M de paramètres) en $O(1)$ appels direct/arrière |

Vérifications intégrées supplémentaires :
- **Symétrie du Hessien et `gradgradcheck` (HVP)** : vérifie $v^\top H w = w^\top H v$ et les différences finies du second ordre.
- **Vérification du déterminisme bit à bit** : exécute des évaluations répétées pour détecter les conditions de concurrence cachées ou les réductions atomiques non déterministes.

---

## 4. `NormChecker` — Multi-normes, marges de précision et détection de pics

Suit la santé des tenseurs, poids, gradients et mises à jour d'optimiseur sans aucune dépendance externe :

- **Métriques multi-normes** : $L_1$, $L_2$, $L_\infty$, RMS, nombre de valeurs non finies (`NaN`/`Inf`), fraction de zéros, **norme spectrale 2D $\sigma_{\max}$** et **rang stable**.
- **Marges de basse précision** :
  - Ratio de saturation finie maximale `FP8 E4M3` (`FP8_E4M3_MAX_FINITE = 448.0`)
  - Risque de sous-normalisation / soupassement `BF16` (`BF16_MIN_NORMAL`)
- **Ratios d'optimisation et flux** :
  - **Ratio gradient / poids** ($\|\nabla W\|_2 / \|W\|_2$)
  - **Ratio mise à jour / poids** ($\|\Delta W\|_2 / \|W\|_2$, zone saine typiquement $10^{-4} \sim 10^{-2}$)
  - **Ratio de flux inter-couches adjacentes** ($\|a_{\ell+1}\|_2 / \|a_\ell\|_2$)
- **Alertes de pics Welford en ligne** : suit la moyenne et la variance courantes des normes par étape grâce à `OnlineWelfordState` d'ordre 4 et émet des alertes `Warn` / `Critical` en cas de pic soudain de z-score.

---

## 5. `DiagnosticsSuite` & `DiagnosticsCallback`

Agrège les instantanés de `JacobianLens`, `GradientChecker` et `NormChecker` au fil des étapes d'entraînement et les exporte sous forme de :

- **JSON RFC 8259** (`to_json()`) pour les portails CI automatisés et l'ingestion de télémétrie
- **Markdown** (`to_markdown()`) pour les journaux d'expériences et les résumés de PR
- **HTML SVG interactif autonome** (`to_html()`) — zéro dépendance JS/CDN externe, rendu intégré dans Jupyter via `_repr_html_()`
- **`DiagnosticsCallback`** : callback enfichable pour les entraîneurs `synop-framework` permettant une surveillance automatique à chaque étape durant le SFT, le RL ou le pré-entraînement.

---

## 6. Démarrage rapide en Python

```python
from synop.inspect import (
    JacobianLens,
    GradientChecker,
    NormChecker,
    DiagnosticsSuite,
)

# 1. Richardson 4th-order finite-difference gradient check
gc = GradientChecker(method="richardson4th", eps=1e-4, rtol=1e-6, atol=1e-8)
report = gc.check_scalar(
    fn=lambda x: sum(v * v * v for v in x),
    analytic_grad=lambda x: [3.0 * v * v for v in x],
    x=[0.5, -1.2, 0.8],
)
assert report["passed"] and report["max_rel_err"] < 1e-9

# 2. Exact Jacobian SVD & dynamical isometry
jl = JacobianLens()
spec = jl.analyze_dense_jacobian([[2.0, 0.0], [0.0, 0.5]])
print("singular_values:", spec["singular_values"], "cond:", spec["condition_number"])

# 3. Norm health + FP8 headroom + Welford spike detection
nc = NormChecker()
norms = nc.compute_tensor_norms([0.1, -0.4, 1.2, 0.8], rows=2, cols=2)

# 4. Unified suite -> JSON / Markdown / Interactive SVG HTML
suite = DiagnosticsSuite()
suite.record_step(step=1, grad_check=report, norm_layers={"fc1": norms})
html_dashboard = suite.to_html()
```
