# Diferencias de 4.º orden de Richardson y `JacobianLens`

:::tldr
- **Objetivo** | Verificar derivadas analíticas de autodiferenciación más allá del piso de ruido de 2.º orden usando diferencias finitas `Richardson4th`, comprobaciones de adjunto JVP/VJP libres de matriz y perfilado espectral con `JacobianLens`.
- **Pipeline** | `GradientChecker` (`Richardson4th` `O(h^4)`, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`) -> `JacobianLens` (SVD Jacobi cíclica exacta para `min(in, out) <= 32`, si no iteración de subespacio Hutchinson + MGS).
- **Garantía** | `#![forbid(unsafe_code)]` en todo `synop-inspect`, productos escalares compensados de Kahan, sondas `PhiloxRng` deterministas y detección temprana de capas desvanecientes, explosivas o con colapso de rango.
:::

---

## 1. Dos verificaciones complementarias de integridad del gradiente

Las pruebas unitarias sobre pérdidas escalares pasan por alto errores sutiles en el paso *backward*, como proyecciones transpuestas, máscaras omitidas o errores de escala. `synop-inspect` separa la verificación de corrección (`GradientChecker`) del perfilado de estabilidad espectral (`JacobianLens`).

Ambos módulos corren en `f64` en Rust puro con sondas deterministas `PhiloxRng` y cero dependencias externas.

:::cards
@card [FD STENCIL] `Richardson4th` (`grad_checker.rs`)
Cancela el término de error de Taylor $O(h^2)$ de las diferencias centradas combinando tamaños de paso $h$ y $h/2$. Usa por defecto `eps = 1e-3`, alcanzando precisión de truncamiento $O(h^4)$ sin reducir $h$ hasta una cancelación severa en coma flotante.

@card [ADJOINT] `check_adjoint_vjp_jvp` (`grad_checker.rs`)
Prueba la identidad libre de matriz $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$ en `16` pares deterministas de sondas gaussianas usando productos escalares compensados de Kahan (`kahan_dot`). Detecta errores de JVP/VJP en $O(1)$ evaluaciones por sonda.

@card [SPECTRUM] `JacobianLens` (`jacobian_lens.rs`)
Extrae valores singulares $\sigma_{\max}, \sigma_{\min}$, número de condición $\kappa$, ganancia cuadrática media $\chi_1$, rango estable y rango efectivo de Shannon. Cambia automáticamente entre SVD Jacobi cíclica exacta e iteración aleatoria de subespacio libre de matriz.

@card [ISOMETRY] `DynamicalIsometryProfile` (`jacobian_lens.rs`)
Acumula $\ln \sigma_{\max}$ a lo largo de las capas ordenadas y señala `worst_vanishing_layer`, `worst_exploding_layer` y `worst_rank_collapse_layer` antes de que un entrenamiento completo desperdicie cómputo.
:::

```mermaid
flowchart TD
    subgraph GC["Corrección de derivadas (grad_checker.rs)"]
        FD["FiniteDiffMethod::Richardson4th<br/>(-f(x+h)+8f(x+h/2)-8f(x-h/2)+f(x-h)) / 6h"]:::copper
        ADJ["check_adjoint_vjp_jvp()<br/>&lt;Jv, u&gt; == &lt;v, J^T u&gt; (kahan_dot)"]:::copper
        HES["check_hessian_symmetry()<br/>&lt;u, Hv&gt; == &lt;v, Hu&gt;"]:::copper
    end

    subgraph JL["Salud espectral (jacobian_lens.rs)"]
        DIM{"min(in_dim, out_dim) &lt;= 32?"}:::teal
        EXACT["J exacto vía JVP/VJP<br/>SVD Jacobi cíclica en matriz de Gram"]:::teal
        MF["Aleatorio libre de matriz<br/>Hutchinson Frobenius + subespacio MGS"]:::teal
        ISO["DynamicalIsometryProfile<br/>chi_1, stable_rank, ganancia log acum."]:::teal
    end

    FD --> GC_OUT["GradCheckReport<br/>|a - n| &lt;= atol + rtol * |n|"]:::copper
    ADJ --> GC_OUT
    HES --> GC_OUT
    DIM -->|"Sí"| EXACT --> ISO
    DIM -->|"No"| MF --> ISO
```

---

## 2. Derivación: central de 2.º orden vs. Richardson de 4.º orden

Al expandir una función suave $f(x)$ en serie de Taylor se obtiene la diferencia centrada simétrica en el paso $t$:

$$
D_2(t) = \frac{f(x + t) - f(x - t)}{2t} = f'(x) + \frac{f'''(x)}{6} t^2 + \frac{f^{(5)}(x)}{120} t^4 + O(t^6)
$$

Evaluar $D_2$ en $t = h$ y $t = h/2$ aísla el error $t^2$ con una razón $4\times$. La extrapolación de Richardson cancela algebraicamente el término $O(h^2)$:

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

Su término principal de truncamiento cae a $-\frac{1}{480} f^{(5)}(x) h^4 = O(h^4)$. Como el error total equilibra el truncamiento frente a la cancelación por redondeo en `f64` IEEE 754 ($\varepsilon_{\text{mach}} / h$ con $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), un orden superior permite un paso $h$ **más grande** y numéricamente estable:

$$
E_{\text{Central}}(h) \approx C_2 h^2 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}
$$

$$
E_{\text{Richardson}}(h) \approx C_4 h^4 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}
$$

:::compare
@col bad `Forward1st` / `Central2nd` de paso ajustado
- `Forward1st` sufre sesgo de truncamiento $O(h)$ y requiere un `h` diminuto (`1e-6`), amplificando el error de cancelación.
- `Central2nd` reduce el sesgo a $O(h^2)$, pero encoger `h` cerca de `1e-6` pierde ~6 dígitos de precisión `f64` por ruido de resta.
- Calcular diferencias finitas completas por coordenada cuesta $O(n)$ pases *forward* y se frena en capas anchas.

@col good `Richardson4th` + comprobaciones de adjunto libres de matriz
- Cancela el error $O(h^2)$ usando 4 evaluaciones simétricas, alcanzando precisión $O(h^4)$ con un `default_eps = 1e-3` seguro.
- Mantiene tres órdenes de magnitud adicionales lejos de la cancelación catastrófica de IEEE 754.
- Se combina con `check_adjoint_vjp_jvp` (`16` sondas `PhiloxRng`) para validar jacobianos completos en $O(1)$ llamadas por sonda.
:::

---

## 3. Comprobaciones de adjunto, simetría del hessiano y determinismo

Las diferencias finitas por coordenada establecen una referencia exacta para vectores de prueba pequeños. En capas de alta dimensión, `GradientChecker` verifica directamente la dualidad del operador lineal sin materializar el jacobiano.

:::steps
#### 1. Verificar gradientes escalares/vectoriales con `Richardson4th`
Llama a `GradientChecker::default()`, que usa `FiniteDiffMethod::Richardson4th`, `eps = 1e-3`, `rtol = 1e-4` y `atol = 1e-5`. Cada elemento aprueba cuando $|a - n| \le \text{atol} + \text{rtol} \cdot |n|$.

#### 2. Comprobar la consistencia de adjunto JVP/VJP en $O(1)$ por sonda
`check_adjoint_vjp_jvp` muestrea pares gaussianos deterministas $(v_k, u_k)$ desde `PhiloxRng::from_seed(seed, RngDomain::TELEMETRY).fork(ADJOINT_PROBE_TAG)`. Compara `kahan_dot(&jv, &u)` frente a `kahan_dot(&v, &jtu)` a lo largo de `adjoint_probes` (por defecto `16`).

#### 3. Confirmar la simetría de segundo orden y corrección de HVP
`check_hessian_symmetry` verifica $\langle u_k, H v_k \rangle = \langle v_k, H u_k \rangle$ mediante `HESSIAN_SYM_PROBE_TAG`. `check_gradgrad` valida productos direccionales hessiano-vector frente a diferencias finitas.

#### 4. Imponer determinismo bit a bit y finitud
`check_determinism_and_finiteness` repite la evaluación `determinism_trials` veces (por defecto `4`), comparando representaciones crudas `f64::to_bits` mientras cuenta salidas no finitas y subnormales.
:::

---

## 4. Valores singulares de `JacobianLens` y detección temprana de inestabilidad

Un gradiente correcto aún puede fallar al entrenar si el jacobiano de la capa encoge o amplifica las señales exponencialmente con la profundidad. `JacobianLens` inspecciona el espectro singular $\{\sigma_i\}$ de cada jacobiano de capa $J \in \mathbb{R}^{\text{out\_dim} \times \text{in\_dim}}$.

Cuando `in_dim.min(out_dim) <= 32` (`EXACT_AUTO_MIN_DIM_THRESHOLD`), materializa $J$ mediante `exact_jacobian_from_jvp` (si `in_dim <= out_dim`) o `exact_jacobian_from_vjp`, y luego resuelve la matriz de Gram más pequeña ($J^\top J$ o $J J^\top$) con un solucionador de valores propios Jacobi cíclico en Rust puro (hasta `128` barridos).

Para capas más anchas, cambia a estimación libre de matriz: sondas Rademacher de Hutchinson con `PhiloxRng` (`hutchinson_probes = 32`) estiman $\|J\|_F^2$, mientras que la iteración de subespacio Gram-Schmidt modificada de dos pasadas (`power_iters = 32`, `top_k = 8`, sobremuestreo `2`) con Rayleigh-Ritz extrae los valores singulares dominantes.

A partir de esos valores, `JacobianLens` señala tres modos de fallo antes de iniciar el entrenamiento:

- **Desvanecimiento**: $\sigma_{\max} < 10^{-3}$ o ganancia singular cuadrática media $\chi_1 = \|J\|_F^2 / \text{in\_dim} < 10^{-3}$.
- **Explosión**: $\sigma_{\max} > 10^2$ o ganancia logarítmica acumulada en rápido crecimiento $\sum \ln \sigma_{\max}$.
- **Colapso de rango**: rango estable normalizado $(\|J\|_F^2 / \sigma_{\max}^2) / \min(\text{in\_dim}, \text{out\_dim}) < 0.15$.

---

## 5. Referencia de plantillas (*stencils*), umbrales y símbolos

:::details Plantillas de `GradientChecker` y valores por defecto de `JacobianLens`
| Componente / Método | Fórmula o regla | Parámetro por defecto |
| :--- | :--- | :--- |
| `FiniteDiffMethod::Forward1st` | $(f(x + h e_i) - f(x)) / h$, error $O(h)$ | `default_eps = 1e-6` |
| `FiniteDiffMethod::Central2nd` | $(f(x + h e_i) - f(x - h e_i)) / (2h)$, error $O(h^2)$ | `default_eps = 1e-4` |
| `FiniteDiffMethod::Richardson4th` | $(-f(x+h) + 8f(x+h/2) - 8f(x-h/2) + f(x-h)) / (6h)$, error $O(h^4)$ | `default_eps = 1e-3` (por defecto) |
| Tolerancia por elemento | $\|a - n\| \le \text{atol} + \text{rtol} \cdot \|n\|$ | `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$ (`kahan_dot`) | `adjoint_probes = 16`, `seed = 0x6AAD_C4EC` |
| `check_determinism_and_finiteness` | `f64::to_bits` exacto, comprobación NaN/Inf y subnormal | `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | Cambio entre SVD Jacobi de Gram exacta vs. libre de matriz | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| Iteración de subespacio libre de matriz | Hutchinson $\|J\|_F^2$ + MGS 2 pasadas + Rayleigh-Ritz | `power_iters = 32`, `top_k = 8`, `hutchinson_probes = 32` |
| `vanishing_threshold` | `sigma_max < t \|\| chi_1 < t` | `1e-3` |
| `exploding_threshold` | `sigma_max > t` | `1e2` |
| `ill_conditioned_threshold` | Número de condición $\kappa = \sigma_{\max} / \sigma_{\min}$ | `1e4` |
| `rank_collapse_ratio` | `stable_rank / min(in_dim, out_dim) < r` | `0.15` |
| Rango efectivo de Shannon | $\exp(-\sum_i p_i \ln p_i)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | Siempre reportado |
:::
