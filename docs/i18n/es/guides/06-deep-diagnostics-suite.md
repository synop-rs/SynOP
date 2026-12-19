# 06 — Suite de diagnóstico profundo (`synop-inspect`)

Los errores numéricos silenciosos —reglas backward personalizadas incorrectas, jacobianos de capa que explotan o se desvanecen, picos de gradiente, saturación FP8 E4M3, subdesbordamiento subnormal en BF16 o reducciones atómicas no deterministas— desperdician días de cómputo en clúster antes de que la curva de pérdida estalle de forma visible.

La **Suite de diagnóstico profundo de SynOP** (`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **0 crates externos**, sondas deterministas `PhiloxRng` de L0) ofrece a los ingenieros de ML introspección matemáticamente rigurosa en tiempo real en **los 6 lenguajes** (Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP y Java 23 Panama FFM / KMP).

---

## 1. Visión general de la arquitectura

```mermaid
flowchart TD
    M["Modelo / Operador personalizado / Paso de entrenamiento"] --> JL["JacobianLens<br/>SVD Jacobi exacto y<br/>Hutchinson / Rayleigh-Ritz sin matrices"]
    M --> GC["GradientChecker<br/>Forward 1.º / Central 2.º /<br/>Richardson 4.º / Adjunto O(1) /<br/>Simetría hessiana / Determinismo"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Espectral/Rango estable<br/>Margen FP8 y BF16<br/>Relación actualización-peso y picos Welford"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["JSON RFC 8259"]
    DS --> MD["Informe Markdown"]
    DS --> HTML["HTML SVG interactivo autocontenido<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(Gancho de entrenador del framework)"]
```

Cada módulo de diagnóstico reside estrictamente en la **Capa 3b** con cero dependencias ascendentes hacia `synop-model` y cero dependencias externas de BLAS/LAPACK, por lo que puedes ejecutar exactamente el mismo verificador matemático dentro de una prueba unitaria de un kernel CUDA personalizado, un bucle de preentrenamiento PyTorch/SynOP, un runtime C++20 de Unreal Engine o una puerta de control CI en pull requests.

---

## 2. `JacobianLens` — Geometría espectral e isometría dinámica

Para una capa $f: \mathbb{R}^{n} \to \mathbb{R}^{m}$, la aplicación lineal local $J = \frac{\partial f(x)}{\partial x} \in \mathbb{R}^{m \times n}$ gobierna tanto la propagación de señales en forward como el flujo de gradientes en backward. `JacobianLens` soporta dos regímenes automáticamente (en `analyze_dynamical_isometry`, las capas con $\min(m, n) \le 32$ usan SVD exacto; las capas más grandes cambian sin interrupción a sondeo sin matrices):

### SVD Jacobi exacto frente a sondeo aleatorizado sin matrices

| Modo | Algoritmo y coste | Fórmulas | Cuándo usarlo |
| :--- | :--- | :--- | :--- |
| **Materialización exacta + SVD Jacobi cíclico** | Materializa $J$ mediante `exact_jacobian_from_jvp` ($n$ llamadas JVP), `exact_jacobian_from_vjp` ($m$ llamadas VJP) o diferencias finitas centrales de 2.º orden (`exact_jacobian_from_fd`). Ejecuta un solucionador propio de valores propios Jacobi cíclico en `f64` puro en Rust (hasta 128 barridos) sobre la matriz de Gram más pequeña ($J^\top J$ si $n \le m$, de lo contrario $J J^\top$). Coste: memoria $O(mn)$, SVD $O(\min(m,n)^3)$. | $\sigma_i = \sqrt{\lambda_i(J^\top J)}$ exacto a precisión de máquina | Operadores pequeños/medianos, activaciones personalizadas, pruebas unitarias, capas con $\min(m,n) \le 32$ |
| **Hutchinson sin matrices + subespacio Rayleigh-Ritz** | Nunca materializa $J$. Combina `hutchinson_probes` (predeterminado `32`) sondas Rademacher deterministas `PhiloxRng` $z_r \in \{-1, +1\}^n$ con iteración de subespacio Gram-Schmidt modificada de dos pasadas (`power_iters=32`, `top_k=8`, sobremuestreo `+2`) + proyección Rayleigh-Ritz. Coste: $O(P + \text{iters} \cdot (k + 2))$ llamadas JVP/VJP, memoria $O((m+n)k)$. | $\widehat{\|J\|_F^2} = \frac{1}{P}\sum_{r=1}^{P} \|J z_r\|_2^2$ (¡exacto en matrices diagonales!), top-$k$ valores singulares $\hat{\sigma}_1 \ge \dots \ge \hat{\sigma}_k$ mediante Rayleigh-Ritz sobre $J^\top J$ | Bloques de atención de alta dimensión, MLPs, ResBlocks, UNets de difusión ($d \ge 256$) |

### Cómo leer `JacobianSpectrumReport`, la isometría dinámica y los mapas de sensibilidad

| Campo / Métrica | Fórmula | Rango saludable e interpretación |
| :--- | :--- | :--- |
| `sigma_max` ($\sigma_{\max}$) | $\|J\|_2 = \max_{\|v\|_2=1} \|Jv\|_2$ | Cercano a $1.0$ por bloque; `< vanishing_threshold` (`1e-3`) marca ganancia evanescente, `> exploding_threshold` (`1e2`) marca ganancia explosiva |
| `sigma_min` ($\sigma_{\min}$) | Menor valor singular de $J$ | Cercano a `0` implica espacio nulo / pérdida de información en ciertas direcciones de entrada |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10` ideal; `> ill_conditioned_threshold` (`1e4`) frena drásticamente a los optimizadores de primer orden |
| `mean_squared_gain_chi1` ($\chi_1$) | $\|J\|_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | **Objetivo de isometría dinámica**: $\chi_1 \approx 1.0$ preserva la varianza de activaciones y gradientes a lo largo de la profundidad |
| `stable_rank` | $\|J\|_F^2 / \sigma_{\max}^2 \in [1, \min(m, n)]$ | Aproximación continua del rango numérico; cae cerca de `1.0` durante el colapso de representaciones (`rank_collapse_ratio = 0.15`) |
| `effective_rank` | $\exp\!\big(-\sum_i p_i \ln p_i\big)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | Entropía de Shannon del espectro singular al cuadrado; mide cuán uniformemente se aprovecha la capacidad |
| `cumulative_log_gain` | $\sum_{\ell=0}^{L} \ln \sigma_{\max}^{(\ell)}$ | Dentro de `DynamicalIsometryProfile`: se mantiene cerca de `0` en pilas isométricas; señala `worst_vanishing_layer`, `worst_exploding_layer` y `worst_rank_collapse_layer` |
| `SensitivityMap` | Normas de columna $\|J_{\cdot, j}\|_2$, normas de fila $\|J_{i, \cdot}\|_2$ | `sensitivity_from_matrix` clasifica `top_influential_inputs` para exponer características atajo o canales de salida muertos |

### Valores predeterminados de `JacobianLensConfig` y guía práctica

| Parámetro | Predeterminado | Función |
| :--- | :--- | :--- |
| `power_iters` | `32` | Barridos de iteración de subespacio sobre $J^\top J$ (súbelo a `48–64` cuando los mayores valores singulares estén muy agrupados) |
| `top_k` | `8` | Número de mayores valores singulares extraídos en modo sin matrices (sobremuestreados internamente en `+2`) |
| `hutchinson_probes` | `32` | Sondas Rademacher deterministas `PhiloxRng` para $\widehat{\|J\|_F^2}$ (súbelo a `64–128` para menor varianza en $\chi_1$) |
| `seed` | `0x51A0_7AC0` | Semilla Philox L0 reproducible para que instantáneas diagnósticas repetidas sean idénticas bit a bit |
| `vanishing_threshold` | `1e-3` | Marca capas con $\sigma_{\max} < 10^{-3}$ en `DynamicalIsometryProfile` y `DiagnosticsSuite` |
| `exploding_threshold` | `1e2` | Marca capas con $\sigma_{\max} > 10^2$ como ganancia explosiva |
| `ill_conditioned_threshold` | `1e4` | Marca capas con $\kappa = \sigma_{\max} / \sigma_{\min} > 10^4$ |
| `rank_collapse_ratio` | `0.15` | Marca capas donde $\text{stable\_rank} / \min(m, n) < 0.15$ |

**Regla práctica para pilas profundas (32–128 capas Transformer):**
Ejecuta `analyze_dynamical_isometry` en la inicialización (paso 0) y tras el calentamiento (paso 500). En una red residual isométrica, el `log_sigma_max` de cada bloque permanece cerca de `0.0` (digamos $[-0.1, +0.15]$) de modo que `total_log_gain` se mantiene acotado en lugar de derivar hacia $\pm 30$ (¡lo que equivale a un escalado de gradiente de $e^{\pm 30} \approx 10^{\pm 13}$!). Usa `sensitivity_from_matrix` en cabezas pequeñas de enrutamiento/compuertas para verificar que ninguna coordenada de entrada domine por sí sola la varianza de salida.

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

## 3. `GradientChecker` — Verificación numérica y de adjuntos en 4 modos

Un error sutil de signo, un factor omitido de la regla de la cadena o un paso (stride) incorrecto de reducción en un kernel backward personalizado puede degradar silenciosamente la calidad del modelo sin provocar un fallo. `GradientChecker` verifica gradientes escalares (`check_scalar_grad`), jacobianos completos (`check_jacobian`), adjuntos sin matrices (`check_adjoint_vjp_jvp`), HVPs de segundo orden (`check_hessian_symmetry`, `check_gradgrad`) y determinismo bit a bit (`check_determinism`).

### Derivación completa y comparación de los 4 modos de verificación

1. **`Forward1st`** — Error de truncamiento $O(h)$ (predeterminado `eps = 1e-6`):
   $$D_f(h) = \frac{f(x + h e_i) - f(x)}{h} = f'(x_i) + \frac{h}{2} f''(x_i) + O(h^2)$$
   Requiere $n + 1$ evaluaciones forward. Comprobación rápida de humo, pero no distingue errores sutiles de $10^{-5}$ en kernels frente al error de truncamiento.

2. **`Central2nd`** — Error de truncamiento $O(h^2)$ (predeterminado `eps = 1e-4`):
   $$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$
   Requiere $2n$ evaluaciones forward. Las perturbaciones simétricas cancelan todos los términos pares de Taylor ($f''$, $f^{(4)}$, $\dots$).

3. **`Richardson4th` (predeterminado)** — Error de truncamiento $O(h^4)$ (predeterminado `eps = 1e-3`):
   Aplicando un paso de extrapolación de Richardson para cancelar el término $O(h^2)$ en $D_c(h)$ y $D_c(h/2)$:
   $$D_R(h) = \frac{4\, D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$
   Requiere $4n$ evaluaciones y elimina tanto los errores $O(h^2)$ como $O(h^3)$.

   > **Por qué `h = 1e-4 .. 1e-3` supera a `h = 1e-7` en IEEE-754 `f64`:**
   > El error numérico total es la suma del **error de truncamiento** y el **error de redondeo por cancelación en punto flotante**:
   > $$E_{\text{total}}(h) \approx C_{\text{trunc}}\, h^p + C_{\text{round}}\, \frac{\epsilon_{\text{mach}}}{h}, \qquad \epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$$
   > Minimizar $E_{\text{total}}(h)$ produce $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$. Para `Central2nd` ($p=2$), $h^* \approx 6 \times 10^{-6}$ (mejor precisión $\sim 10^{-11}$); para `Richardson4th` ($p=4$), $h^* \approx 7 \times 10^{-4}$ (¡mejor precisión **$\sim 10^{-13}$**!). Elegir $h = 10^{-7}$ desperdicia 7 dígitos por cancelación catastrófica en $f(x+h) - f(x-h)$ sin ganar nada por reducir $h^4$. Usa `Richardson4th` con `eps=1e-4..1e-3` siempre que verifiques operadores de alta curvatura como Softmax, LogSumExp, RMSNorm, RoPE o log-probs SDE.

4. **Prueba de adjunto VJP–JVP sin matrices `O(1)`** (`check_adjoint_vjp_jvp`):
   Las diferencias finitas escalan como $O(n)$ pasadas forward, lo que las hace inviables en un kernel de atención o MoE de 10M parámetros. Por definición de la transpuesta, para **cualquier** tangente de entrada aleatoria $v \in \mathbb{R}^n$ y cotangente de salida $u \in \mathbb{R}^m$:
   $$\langle \mathrm{JVP}(v),\; u \rangle = \langle J v,\; u \rangle \stackrel{?}{=} \langle v,\; J^\top u \rangle = \langle v,\; \mathrm{VJP}(u) \rangle$$
   Ejecutar `adjoint_probes = 16` pares deterministas `PhiloxRng` verifica un kernel personalizado arbitrariamente grande en **$O(1)$ llamadas forward + backward** hasta el épsilon de máquina de punto flotante.

### Referencia rápida de selección de modo

| Modo | Llamadas forward/backward | Error de truncamiento | `eps` predeterminado | Mejor caso de uso |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ forward | $O(h)$ | `1e-6` | Prueba rápida de humo durante prototipado |
| `Central2nd` | $2n$ forward | $O(h^2)$ | `1e-4` | `gradcheck` estándar en operadores pequeños/medianos |
| `Richardson4th` | $4n$ forward | **$O(h^4)$** | `1e-3` | Verificación de alta precisión en operadores curvos (Softmax, RMSNorm, RoPE, SDEs) |
| `check_adjoint_vjp_jvp` | $16$ JVP + $16$ VJP | $\epsilon$ de máquina | N/A | Capas a escala de producción ($10^5\text{–}10^8$ parám.) en tiempo $O(1)$ |

### Tolerancias de aprobación/fallo y comprobaciones de segundo orden / determinismo

- **Criterio de aprobación por elemento**: $|a_i - n_i| \le \text{atol} + \text{rtol} \cdot |n_i|$ (predeterminados `rtol = 1e-4`, `atol = 1e-5`), informando `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst` y `non_finite_count`.
- **Simetría hessiana (`check_hessian_symmetry`)**: Sondea $u^\top (H v) \stackrel{?}{=} v^\top (H u)$ mediante `adjoint_probes` pares aleatorios usando un cierre HVP. Detecta de inmediato reglas rotas de doble-backward o segundo orden.
- **Gradiente de gradiente (`check_gradgrad`)**: Verifica un producto hessiano-vector direccional analítico $H(x)v$ frente a diferencias finitas de $\nabla f(x + t v)$ a lo largo de la dirección $v$ usando el esquema configurado (`Forward1st` / `Central2nd` / `Richardson4th`).
- **Determinismo bit a bit (`check_determinism`)**: Invoca `eval_fn` `determinism_trials = 4` veces y compara los patrones binarios IEEE-754 crudos (`f64::to_bits`), informando `bitwise_deterministic`, `max_drift`, `non_finite_count` y `subnormal_count` para atrapar reducciones `atomicAdd` no deterministas en GPU o búferes sin inicializar.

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

## 4. `NormChecker` — Multinorma, margen de precisión y alertas de picos Welford

`NormChecker` (`crates/synop-inspect/src/norm_checker.rs`) inspecciona pesos, gradientes, activaciones y actualizaciones del optimizador en cada paso de entrenamiento con memoria $O(1)$ por capa.

### Métricas de un solo tensor (`TensorNormMetrics` mediante `compute_tensor_norms`)

| Métrica | Definición matemática | Propósito diagnóstico |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm` | $\sum |x_i|$, $\sqrt{\sum x_i^2}$, $\max |x_i|$ | Energía global, dispersión frente a magnitud densa, pico atípico |
| `rms_norm` | $\sqrt{\frac{1}{N} \sum x_i^2}$ | Escala normalizada por dimensión comparable entre capas de distinto ancho |
| `crest_factor` | $L_\infty / \max(\text{RMS}, \epsilon)$ | Agudeza de valores atípicos; advierte en `15.0`, crítico en `50.0` (predice saturación de cuantización y explosión de logits de atención) |
| `zero_fraction` | $\frac{1}{N} \sum \mathbb{1}[x_i = 0]$ | Detector de ReLU muertas, LoRA colapsado o canales enmascarados (`dead_fraction_warn = 0.5`) |
| `subnormal_fraction` | Fracción de subnormales IEEE-754 `f32` | Detecta pérdida de precisión y trampas de rendimiento en ruta lenta CPU/GPU |
| `nan_count`, `pos_inf_count`, `neg_inf_count` | Conteos exactos no finitos (`has_non_finite`) | Hallazgo inmediato `Critical` sin abortar la generación del resumen |
| `fp8_e4m3_headroom_db` | $20 \log_{10}\!\big(\frac{448.0}{\max(L_\infty, \epsilon)}\big)$ | Margen en dB por debajo de `FP8_E4M3_MAX_FINITE = 448.0`; **¡negativo = desbordamiento/saturación FP8!** |
| `bf16_min_normal_margin` | $\log_{10}\!\big(\frac{\min_{x_i \neq 0}|x_i|}{2^{-126}}\big)$ | Décadas por encima de `BF16_MIN_NORMAL = f32::MIN_POSITIVE`; **¡negativo = riesgo de subdesbordamiento BF16!** |
| `spectral_norm` y `stable_rank` | $\sigma_{\max}(W)$ (20 iteraciones de potencia) y $\|W\|_F^2 / \sigma_{\max}^2$ | Calculados siempre que se pasa `matrix_shape = (rows, cols)`; rastrea colapso de rango de pesos y crecimiento de Lipschitz |

### Razones de capa por paso, flujo y picos Welford en línea de 4.º orden (`observe_step`)

Cuando pasas capas ordenadas (`weights`, opcionalmente `grads`, `activations`, `updates`, `weight_shape`) a `observe_step(step, layers, grad_clip_threshold)`:

1. **Razón gradiente-peso** ($\|\nabla W\|_2 / \|W\|_2$): Advierte en `grad_weight_ratio_warn = 1.0`, crítico en `grad_weight_ratio_critical = 10.0`.
2. **Razón actualización-peso** ($\|\Delta W\|_2 / \|W\|_2$): Indicador clásico de estabilidad Karpathy/DeepMind: **la zona saludable suele estar entre $10^{-4}\text{–}10^{-2}$**. `NormCheckerConfig` alerta por debajo de `update_weight_ratio_min = 1e-5` (capa congelada o con paso insuficiente), advierte por encima de `update_weight_ratio_max = 1e-2` y marca crítico por encima de `update_weight_ratio_critical = 1e-1` (tamaño de paso que sobrepasa la escala de los parámetros).
3. **Razón de flujo de gradiente entre capas adyacentes** (`LayerFlowRatio`): Calcula $\|\nabla_{\text{from}}\|_2 / \max(\|\nabla_{\text{to}}\|_2, \epsilon)$ entre capas consecutivas con gradientes finitos, alertando fuera de `[layer_flow_ratio_min = 1e-2, layer_flow_ratio_max = 1e2]` (y `Critical` fuera de `[1e-3, 1e3]`), junto con monitorización opcional de `activation_norms` para atrapar atenuaciones forward/backward.
4. **Detección de picos Welford en línea**: Mantiene un `OnlineWelfordState` de 4.º orden por `path_id` con media y varianza en streaming sobre la norma $L_2$ del gradiente de cada capa. Una vez calentado, cualquier paso con $|g_t - \mu| / \sigma > \text{z\_score\_spike\_threshold}$ (predeterminado `4.0` en `NormChecker`, `4.5` en `DiagnosticsCallback`) emite un hallazgo `Warn` con el `grad_norm_z_score` exacto.
5. **Seguimiento de saturación del recorte (clip)**: Registra `clip_saturated` por capa y `clip_saturation_rate` / `global_clip_saturation_rate()` a lo largo de los pasos: una saturación sostenida `> 50%` significa que tu tasa de aprendizaje o escalado de pérdida está luchando contra el recortador de gradientes en cada paso.

### Resumen de umbrales de `NormCheckerConfig`

| Campo de config | Predeterminado | Disparador de severidad |
| :--- | :--- | :--- |
| `update_weight_ratio_min` / `_max` / `_critical` | `1e-5` / `1e-2` / `1e-1` | `Warn` fuera de `[1e-5, 1e-2]`; `Critical` por encima de `1e-1` |
| `grad_weight_ratio_warn` / `_critical` | `1.0` / `10.0` | `Warn` por encima de `1.0`; `Critical` por encima de `10.0` |
| `crest_factor_warn` / `_critical` | `15.0` / `50.0` | `Warn` por encima de `15.0`; `Critical` por encima de `50.0` |
| `layer_flow_ratio_min` / `_max` | `1e-2` / `1e2` | `Warn` fuera de `[1e-2, 1e2]`; `Critical` fuera de `[1e-3, 1e3]` |
| `dead_fraction_warn` | `0.5` | `Warn` cuando la fracción de ceros exactos supera `50%` |
| `z_score_spike_threshold` | `4.0` | `Warn` cuando el z-score Welford del gradiente $L_2$ por capa supera `4.0σ` |
| `spectral_power_iters` / `eps` | `20` / `1e-12` | Controla la precisión de $\sigma_{\max}$ 2D y el piso de seguridad contra división por cero |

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

## 5. `DiagnosticsSuite` y `DiagnosticsCallback`

`DiagnosticsSuite` unifica las salidas de `NormChecker`, `JacobianLens` y `GradientChecker` en un único `DiagnosticsSnapshot` con **exportadores sin dependencias**:

- **JSON RFC 8259 (`to_json()` / `export_json()`)**: JSON estrictamente conforme: los flotantes no finitos (`NaN`, `±Inf`) se serializan como `null` mientras los conteos enteros exactos `nan_count` / `pos_inf_count` permanecen intactos. Ideal para puertas de regresión en CI:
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
- **Markdown estilo GitHub (`to_markdown()` / `export_markdown()`)**: Listo para pegar en comentarios de PR, registros de experimentos o resúmenes de Slack/GitHub Actions.
- **HTML SVG interactivo autocontenido (`to_html()` / `export_html()` + `_repr_html_()` en Python)**: Cero JS externo ni enlaces CDN: se abre sin conexión en cualquier navegador y se renderiza automáticamente en línea dentro de notebooks de Jupyter.
- **`DiagnosticsCallback` (`synop-framework`)**: Se conecta directamente a cualquier entrenador de Capa 6 (`SftTrainer`, `GrpoTrainer`, `PpoTrainer`, `DpoTrainer`, `EnvPpoTrainer`, etc.). Configura `DiagnosticsCallbackConfig { model_name, every_n_steps, max_history, spike_z_threshold, stop_on_critical }`, o adjunta `DiagnosticsCallback::with_probe(cfg, probe_fn)` para inyectar instantáneas completas de `JacobianLens` / `NormChecker` cada $N$ pasos.
- **Patrón de puerta CI automatizada**: Analiza `to_json()` al final de una prueba de humo de 10 pasos y haz fallar el pipeline si `summary.has_critical == true` o `summary.grad_check_passed_count < summary.grad_check_count`, atrapando kernels personalizados rotos, NaNs o desbordamientos FP8 *antes* de lanzar una ejecución multinodo.

---

## 6. Ejemplos ejecutables completos en los 6 lenguajes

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

### 4. C++20 (`synop/diagnostics.hpp`, limpio con `-fno-exceptions`)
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

## 7. Hoja de triaje diagnóstico

Utiliza este mapa de referencia rápida cada vez que una ejecución de entrenamiento se estanque, diverja o produzca gradientes inesperados:

| Síntoma observado | Métrica / herramienta a comprobar | Causa raíz probable | Solución concreta |
| :--- | :--- | :--- | :--- |
| La pérdida se estanca de inmediato en un nuevo operador personalizado | `GradientChecker::check_adjoint_vjp_jvp` y `check_scalar_grad` (`Richardson4th`) | Inversión de signo, transpuesta omitida o escala de reducción faltante en VJP personalizado | Corrige la fórmula backward hasta que `adjoint` pase a $\epsilon$ de máquina y `Richardson4th` pase `< 1e-8` |
| Una red profunda solo entrena capas superiores; las iniciales están congeladas | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) y `NormChecker::flow_ratios` | $\sigma_{\max} \ll 1$ o $\chi_1 \ll 1$ en cuello de botella o rama residual | Cambia a inicialización ortogonal/muP, añade Pre-LN / RMSNorm o escala las ramas residuales por $1/\sqrt{2L}$ |
| `NaN` repentino tras cientos de pasos saludables | `NormChecker`: `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | Valor atípico en logits de atención o saturación FP8 E4M3 (`> 448.0`) | Activa QK-Norm / soft-capping de logits, aplica ecualización de canales SmoothQuant, añade `VerifiedGrads::clip_and_verify` |
| El entrenamiento oscila; los pesos derivan descontroladamente | `update_to_weight_ratio > 1e-2` (o `> 1e-1` crítico) y `clip_saturation_rate > 0.5` | Tasa de aprendizaje demasiado alta o warmup de AdamW demasiado corto | Reduce el LR pico 2–3×, alarga el warmup y verifica que `update_to_weight_ratio` se estabilice en $10^{-4}\text{–}10^{-2}$ |
| Pérdida silenciosa de precisión en BF16 / precisión mixta | `bf16_min_normal_margin < 0` o `subnormal_fraction` en aumento | Gradientes o pérdidas minúsculas colapsando a subnormales BF16 o cero | Activa escalado dinámico de pérdida `GradScaler` o mantén acumuladores y reducciones de log-prob en `f32` |
| Colapso de representación / LoRA (baja diversidad de salida) | `stable_rank` / `effective_rank` desplomándose hacia `1.0`; `zero_fraction > 0.5` | Decaimiento de pesos demasiado agresivo, unidades ReLU muertas o dominancia de gradiente de rango 1 | Cambia ReLU por SiLU/GELU, reduce weight decay en normas/sesgos, revisa `GradConflictAnalyzer` para tareas opuestas |
| La misma semilla produce curvas de pérdida distintas entre ejecuciones | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | `atomicAdd` no determinista en GPU, dropout sin semilla o condición de carrera | Habilita kernels de reducción deterministas y pasa semillas L0 `PhiloxRng` a todas las operaciones estocásticas |
| Un optimizador de 2.º orden / MAML / meta-grad diverge | `GradientChecker::check_hessian_symmetry` y `check_gradgrad` | Grafo HVP de segundo orden asimétrico u obsoleto (`u^T H v != v^T H u`) | Retén correctamente el grafo de cómputo de primer orden y verifica la simetría HVP por debajo de `< 1e-6` antes de entrenar |
