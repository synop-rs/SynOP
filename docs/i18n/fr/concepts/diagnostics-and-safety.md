# Suite de diagnostics complets : explosion de gradients, entropie LLM, blocage DType/matériel/OS et `JacobianLens`

:::tldr
- **Problème résolu** | Les pannes d'exécution en deep learning et LLM ne viennent pas uniquement d'erreurs de formules de rétropropagation : elles couvrent aussi **l'explosion ou la disparition des gradients**, **`NaN`/`Inf` et débordements**, **l'effondrement d'entropie et l'emballement des logits LLM**, **les conflits de DType par génération GPU**, **les instructions ISA non prises en charge** et **l'absence d'appels système ou bibliothèques OS**.
- **Architecture unifiée** | SynOP réunit `synop-inspect` (`NormChecker`, `LogitEntropyForensics`, `GradientChecker`, `JacobianLens`, analyseurs forensiques), `synop-dist` (`DTypeCompatibilityResolver`), `synop-hal` (`GpuArchProfile`) et `synop-pal` (abstraction OS et repli `dlopen` dynamique) dans un **dispositif intégré de contrôle d'erreurs et de compatibilité**.
- **Support runtime et langages** | `#![forbid(unsafe_code)]` sur tout `synop-inspect`, produit scalaire compensé de Kahan, sondes `PhiloxRng` déterministes, rapports `DiagnosticsSuite` (JSON/Markdown/HTML) et parité sur 6 langages : **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. Terminologie essentielle

- **Explosion / disparition des gradients (*Gradient Exploding / Vanishing*)** : au fil de la rétropropagation, la norme des gradients par couche (`||∇W||₂`) croît exponentiellement jusqu'à faire diverger les poids, ou s'effondre vers `0` en bloquant l'apprentissage des premières couches. SynOP les détecte tôt grâce au ratio entre couches adjacentes (`layer_flow_ratio`) et au gain logarithmique cumulé ($\sum \ln \sigma_{\max}$).
- **Saturation du clipping (*Clip Saturation*)** : état dans lequel `clip_grad_norm` est déclenché à presque chaque étape, écrasant l'information de direction des gradients (`global_clip_saturation_rate`).
- **Facteur de crête (*Crest Factor*, $L_\infty / \text{RMS}$)** : rapport entre la valeur absolue maximale et l'amplitude RMS d'un tenseur. Quelques valeurs aberrantes (*outliers*) dans un canal particulier font immédiatement échouer la quantification `FP8` (`448.0`) ou `FP16` même si moyenne et variance paraissent saines.
- **Pic z-score Welford en ligne** : méthode statistique maintenant moyenne et variance en mémoire $O(1)$ sans historique complet afin de signaler en temps réel toute norme de gradient dépassant $4\sigma$ par rapport à sa distribution habituelle.
- **Différences finies (`Richardson4th`) et adjonction (*Adjointness*)** : la vérification combine la différentiation numérique 4 points (`Richardson4th` : erreur $O(h^4)$) et l'identité de dualité $\langle Jv, u \rangle = \langle v, J^\top u \rangle$ pour déceler les bugs dans l'implémentation même de l'autograd.
- **Valeurs singulières, conditionnement et rang stable (`JacobianLens`)** : à partir des valeurs singulières $\{\sigma_i\}$ du jacobien $J$, calcule le nombre de conditionnement $\kappa = \sigma_{\max}/\sigma_{\min}$, le gain quadratique moyen $\chi_1 = \|J\|_F^2/\text{in\_dim}$ et le rang stable $\|J\|_F^2/\sigma_{\max}^2$ afin d'anticiper l'effondrement de rang et la divergence dès l'initialisation.

---

## 2. Axes d'erreurs récurrents en production et contrôle intégré SynOP

Les causes réelles de panne ou de stagnation dans les systèmes DL/LLM convergent vers **9 axes**. SynOP déploie un détecteur, une garde préalable ou un repli sûr dédié à chacun afin de bloquer toute corruption silencieuse à chaque couche.

| Axe d'erreur récurrent | Symptôme et risque | Détecteur / Garde SynOP et seuils par défaut |
| :--- | :--- | :--- |
| **`NaN` / `Inf` / débordement** | Un seul `NaN` contamine le momentum `AdamW` et tous les poids | Verrou 4 o `DeviceNumericStatus` + `push_non_finite_warning` / `push_overflow_warning` (`stderr`/callback) |
| **Explosion · disparition · pics de gradients** | Divergence vers `NaN` ou gel des premières couches | `NormChecker` : `grad_weight_ratio` (`warn=1.0`, `critical=10.0`), `layer_flow_ratio` (`[1e-2, 1e2]`), Welford `z_score_spike_threshold=4.0` |
| **Mise à jour excessive / nulle · saturation du clip** | LR trop grand ou trop faible, perte de direction par clipping continu | `update_weight_ratio` (`||ΔW||₂/||W||₂`, sain `[1e-5, 1e-2]`, critique `1e-1`), `global_clip_saturation_rate` |
| **Effondrement d'entropie LLM · emballement des logits** | Répétitions/surconfiance, dégénérescence uniforme, overflow `f32` de `exp(88.7)`, *attention sink* | `analyze_logit_entropy` (`LogitEntropyConfig` : `overflow_logit_threshold=80.0`, `low=0.02`, `high=0.98`, `z_loss_mean`, `perplexity`), `analyze_attention_weights`, `analyze_moe_routing` |
| **Outliers et effondrement basse précision** | Écrêtage `FP8 E4M3` (`448.0`), sous-dépassement `BF16`, neurones morts | `crest_factor` (`warn=15.0`, `critical=50.0`), `dead_fraction_warn=0.5`, `ActivationDistributionProbe`, `QuantSensitivityForensics` |
| **Conflit multi-tâches · faible SNR · surapprentissage** | Annulation mutuelle de gradients entre tâches, bruit de micro-lot excessif | `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `ParamMatrixSpectralAnalyzer` (Heavy-Tail / MP), Linear CKA / Procrustes |
| **Bug d'autograd · effondrement de rang** | Erreur de transposition, masque absent, facteur d'échelle faux, chute de dimension | `GradientChecker` (`Richardson4th` $O(h^4)$, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`, déterminisme `f64::to_bits`) + `JacobianLens` |
| **Erreur DType · conflit de cluster hétérogène** | Échec `BF16` sur Volta, `NVFP4` sur `CUDA < 12.8`, `FP8` sur `NCCL < 2.24` | `DTypeCompatibilityResolver` (`RuntimeSystemProfile`, `AutoFallback`/`StrictError`, promotion transport `BF16`, `recommend_grad_scaler`) — voir [Garde de compatibilité DType matériel · CUDA · NCCL](hardware-dtype-compatibility-guard.html) |
| **Instructions / bibliothèques non prises en charge (matériel/OS)** | `wgmma` Hopper sur SM100/SM120, JIT AVX2 hors x86, `libnccl.so.2` absent, `mmap` hors Unix | `GpuArchProfile::supports_flash_attention_version()`, `synop-pal` `DynamicLib`/`LibrarySearchPolicy`, repli lecture fichier hors Unix, interpréteur sûr hors x86 — voir [OS PAL et `dlopen` dynamique](os-pal-and-dynamic-dlopen.html) |

> **Connexions clés** :
> - **Surveillance entropie et logits LLM (`ext.rs`)** : `analyze_logit_entropy()` calcule à l'aide d'un log-sum-exp stabilisé l'entropie de Shannon normalisée par position (`normalized_entropy = H / ln(V)`), la perplexité, la marge Top-1/Top-2, `z_loss_mean` et `overflow_risk_positions` (`|logit| > 80.0`) afin de détecter précocement **surconfiance (`<= 0.02`), dégénérescence aléatoire (`>= 0.98`) et débordement softmax**.
> - **Blocage préalable matériel/OS** : avant l'exécution, `GpuArchProfile` filtre les instructions ISA incompatibles par génération SM (`wgmma` vs `tcgen05`/TMEM vs block-scale `sm_120`), tandis que `synop-pal` et `synop-graph` (`x86_jit.rs`) basculent vers des replis sûrs avant d'appeler `mmap`, `dlopen` ou `AVX2+FMA` non pris en charge.

---

## 3. Architecture principale

:::cards
- **Surveillance temps réel (`norm_checker.rs`, `telemetry_reports.rs`)** | `NormChecker` suit par couche `L2`, `L_inf`, `RMS`, facteur de crête, fraction morte, ratio de flux inter-couches, saturation du clipping et pics Welford, puis émet immédiatement les alertes `NaN`/`Overflow`
- **Forensique poids / gradients / quantification (`param_grad.rs`, `ext.rs`)** | `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `ParamMatrixSpectralAnalyzer` (MP/Heavy-Tail), `QuantSensitivityForensics` et `RepresentationSimilarityProbe` (Linear CKA/Procrustes)
- **Vérification d'intégrité autograd (`grad_checker.rs`)** | Différences finies `Richardson4th` ($O(h^4)$), contrôle d'adjonction JVP/VJP sans matrice par produit de Kahan (`16` paires), symétrie du hessien et déterminisme bit à bit (`4` essais)
- **Spectre jacobien et rapport unifié (`jacobian_lens.rs`, `diagnostics.rs`)** | SVD cyclique de Jacobi exacte si `min(in, out) <= 32`, bascule automatique vers Hutchinson + itération de sous-espace MGS 2 passes au-delà ; `DiagnosticsSuite` exporte en JSON/Markdown/HTML
:::

```mermaid
flowchart TD
    TRAIN["Requête d'entraînement / inférence (modèle, DType, matériel, OS)"]:::copper
    GATE["Gardes préalables : GpuArchProfile + DTypeCompatibilityResolver + synop-pal"]:::slate
    NORM["NormChecker : explosion/disparition, crête, neurones morts, pics Welford"]:::copper
    LLM["Entropie et routage LLM : analyze_logit_entropy, attention_weights, moe_routing"]:::copper
    ALERT["telemetry_reports : alertes NaN/Inf/overflow et télémétrie 48 o"]:::slate
    FOR["Forensique : GradConflict, SNR, Heavy-Tail, sensibilité quant, CKA"]:::teal
    GC["GradientChecker : Richardson4th O(h^4), adjonction, hessien, déterminisme"]:::teal
    JL["JacobianLens : SVD Jacobi ou Hutchinson+MGS (chi_1, stable_rank)"]:::teal
    SUITE["DiagnosticsSuite : sévérité SeverityLevel et rapports JSON/MD/HTML"]:::copper

    TRAIN --> GATE
    GATE --> NORM
    GATE --> LLM
    GATE --> FOR
    GATE --> GC
    GATE --> JL
    NORM --> ALERT
    LLM --> ALERT
    NORM --> SUITE
    LLM --> SUITE
    ALERT --> SUITE
    FOR --> SUITE
    GC --> SUITE
    JL --> SUITE
```

---

## 4. Différences par rapport à l'approche classique

:::compare
- **Simple courbe de perte · `print(grad.norm())` manuel** | Le problème n'est découvert qu'après l'explosion en `NaN`. Impossible d'isoler la couche dont le facteur de crête dépasse `50`, qui sature la limite `FP8` (`448.0`), dont les gradients multi-tâches s'annulent ou dont la transposition autograd est fausse.
- **Suite intégrée SynOP `synop-inspect`** | Rassemble surveillance runtime (`NormChecker` + alertes `NaN`/overflow), forensique statistique et de quantification (`param_grad.rs` + `ext.rs`), validation autograd $O(h^4)$ (`GradientChecker`) et diagnostic spectral (`JacobianLens`) dans un rapport `DiagnosticsSuite` unique.
:::

---

## 5. Flux d'exécution et correspondance sur 6 langages

:::steps
1. **Vérification d'exactitude après développement ou portage (`GradientChecker`)** : tout nouveau noyau ou couche valide d'abord `Richardson4th` (`eps = 1e-3`, `rtol = 1e-4`, `atol = 1e-5`), `check_adjoint_vjp_jvp` (`16` paires) et `check_determinism_and_finiteness` (`4` essais).
2. **Contrôle de santé à l'initialisation (`JacobianLens`)** : `analyze_dynamical_isometry()` inspecte $\sigma_{\max}$, $\kappa$, $\chi_1$ et le rang stable par couche pour repérer d'avance disparition (`worst_vanishing_layer`), explosion (`worst_exploding_layer`) et effondrement de rang (`worst_rank_collapse_layer`).
3. **Surveillance continue à chaque étape (`NormChecker` + alertes)** : `observe_step()` suit `grad_weight_ratio`, `update_weight_ratio`, `crest_factor`, `layer_flow_ratio`, `global_clip_saturation_rate` et les pics z-score Welford, tout en émettant un callback ou une trace `stderr` dès qu'un `NaN` ou débordement survient.
4. **Forensique approfondie et export (`ext.rs` + `DiagnosticsSuite`)** : avant quantification, `ActivationDistributionProbe` et `QuantSensitivityForensics` isolent les canaux aberrants, puis les résultats sont exportés via `to_json()`, `to_markdown()` ou `to_html()`.
5. **Appels équivalents dans 6 langages** : `NormChecker`, `GradientChecker`, `JacobianLens` et `DiagnosticsSuite` sont exposés via l'ABI C99 (`synop_c_inspect.h`) en **Rust · Python (`synop.inspect`) · TypeScript (`synop-node`) · C99/C++20 (`synop/inspect.hpp`) · C#/Unity (`SynOP.Inspect`) · Java 23 (`rs.synop.inspect`)**.
:::

---

## 6. Limites actuelles et points d'attention

- **Points non lisses en différences finies** : autour des angles de `ReLU`, `abs` ou `max` ($x = 0$), le schéma à 4 points `Richardson4th` peut enjamber deux pentes distinctes et augmenter l'erreur numérique.
- **Différences finies en basse précision (`FP16`/`BF16`)** : l'epsilon machine élevé fait dominer l'erreur d'annulation catastrophique ; les validations précises de gradients s'exécutent impérativement en accumulation `f64` (valeur par défaut de `synop-inspect`).
- **Variance de l'estimateur spectral sans matrice** : pour `min(in, out) > 32`, l'approximation stochastique Hutchinson + MGS 2 passes nécessite d'augmenter `hutchinson_probes` et `power_iters` afin de suivre précisément des pics étroits de valeurs singulières.

---

:::details Spécification d'implémentation (seuils `NormChecker`, dérivation `Richardson4th` et paramètres `JacobianLens`)

**1. Extrapolation centrale d'ordre 2 vs `Richardson4th`** (combinaison de $t = h$ et $t = h/2$ annulant le terme en $O(h^2)$) :

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

Alors que le pas optimal de `Central2nd` vaut $h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$, `Richardson4th` atteint $h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}$, ce qui permet d'employer un `eps = 1e-3` sûr et éloigné de la zone d'annulation IEEE 754.

**2. Principaux seuils et constantes par défaut (`norm_checker.rs` / `grad_checker.rs` / `jacobian_lens.rs`)**

| Composant / Seuil | Signification | Valeur par défaut |
| :--- | :--- | :--- |
| `update_weight_ratio` (`min`/`max`/`critical`) | Ratio de mise à jour des paramètres `\|\|ΔW\|\|₂ / \|\|W\|\|₂` | `1e-5` / `1e-2` / `1e-1` |
| `grad_weight_ratio` (`warn`/`critical`) | Ratio gradient / poids `\|\|∇W\|\|₂ / \|\|W\|\|₂` | `1.0` / `10.0` |
| `crest_factor` (`warn`/`critical`) | Facteur de crête d'outliers `L_inf / RMS` | `15.0` / `50.0` |
| `layer_flow_ratio` (`min`/`max`) | Ratio de propagation des normes entre couches adjacentes | `1e-2` / `1e2` |
| `dead_fraction_warn` | Alerte de fraction d'éléments morts exactement à `0` | `0.5` |
| `z_score_spike_threshold` | Alerte de pic de gradient Welford en ligne | `4.0` |
| `FP8_E4M3_MAX_FINITE` / `BF16_MIN_NORMAL` | Références de marge de plage dynamique | `448.0` / `2^-126` |
| `LogitEntropyConfig` (`overflow` / `low` / `high`) | Emballement des logits LLM et effondrement/dégénérescence d'entropie | `80.0` / `0.02` / `0.98` |
| `FiniteDiffMethod::Richardson4th` | Schéma de différences finies 4 points par défaut | `eps = 1e-3`, `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | Sondes d'adjonction avec produit de Kahan | `adjoint_probes = 16`, `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | Bascule SVD Jacobi exacte vs sans matrice | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| `vanishing` / `exploding` / `ill_conditioned` / `rank_collapse` | Seuils d'alerte `JacobianLens` | `1e-3` / `1e2` / `1e4` / `0.15` |
| `HwTelemetrySample` | POD de temporisation monotone et pic VRAM | `48 o` (`align 8`, tampon circulaire sans verrou) |
:::
