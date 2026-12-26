# Calibrated System-1 Decisions & RLCD (`synop-serve::exec::decision` & `synop-framework::rl::calibrated_decision`)

:::tldr
- **Problem Solved** | Free-form autoregressive chain-of-thought imposes a multi-token verbalization tax on classification, routing, safety gating, and rubric scoring while producing uncalibrated verbal confidence.
- **Unified Design** | Layer 5 (`synop-serve::exec::decision`) evaluates prefix-free `CandidateSuffixTrie` paths, typed `DecisionPrimitive`s, exact statistical calibration (`ECE`, `MCE`, `Brier`, `NLL`, damped Newton-Raphson `TemperatureScaler`), and `EscalationPolicy` gating; Layer 6 (`synop-framework::rl::calibrated_decision`) trains policies directly with strictly proper scoring rules (`ProperScoringRule`), smooth listwise margins (`TreeListwiseMarginLoss`), frozen reference `KL(p_θ || p_ref)` anchoring, and exact trie-edge backpropagation (`tree_path_calibrated_step`).
- **Scope & Parity** | 100% model-agnostic (`INV-5`: zero training imports in Layer 5, zero model-family assumptions in either layer) with C99 FFI (`synop_c_serve.h`, `synop_c_rl.h`) and 7-language bindings (**Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go**).
:::

---

## 1. System-1 Calibrated Decisions vs. Autoregressive Verbalization Tax

When a serving runtime needs a bounded verdict — binary pass/fail, $K$-way tool/route selection, or an ordinal rubric rating — generating a free-form natural-language explanation incurs three costs:

1. **Sequential decode latency**: Autoregressive generation executes $O(L_{\text{out}})$ serial memory-bandwidth-bound forward steps before emitting the final answer token.
2. **Parse fragility**: Downstream controllers must extract structured verdicts from unconstrained text strings.
3. **Uncalibrated confidence**: Self-reported confidence strings (for example, `"90% sure"`) are weakly coupled to actual sequence likelihoods and routinely fail selective-prediction error bounds.

SynOP separates fast **System-1 calibrated decisions** from expensive **System-2 deliberation**:

```mermaid
flowchart LR
    CTX["Context Logits / Prefix KV"]:::copper
    TRIE["CandidateSuffixTrie<br/>Prefix-Free Arena Trie"]:::teal
    PRIM["DecisionPrimitive<br/>Binary · Choice · OrdinalScore"]:::teal
    TEMP["TemperatureScaler<br/>u = ln(T) Newton-Raphson"]:::copper
    GATE["EscalationPolicy<br/>Confidence · Margin · Entropy"]:::slate
    S1["FastAccept (System-1)<br/>0-Extra-Step Verdict"]:::teal
    S2["EscalateSystem2<br/>Full Deliberation / CoT"]:::copper

    CTX --> TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"all bounds pass"| S1
    GATE -->|"any bound violated"| S2
```

:::compare
@col a Autoregressive Verbalization (System-2 Always)
- Decodes $L_{\text{out}}$ tokens sequentially for every request regardless of problem difficulty.
- Produces unnormalized free text requiring regex or JSON post-parsing.
- Cannot directly optimize candidate probability calibration without external reward models.

@col b Non-Autoregressive System-1 + Selective Escalation
- **Single-token candidates**: scores all $K$ candidates in **$O(1)$ zero extra decode steps** directly from the context-end logit vector.
- **Multi-token candidates**: shares every common prefix edge once in a prefix-free arena trie.
- Routes confident decisions through `FastAccept` and reserves System-2 compute strictly for `EscalateSystem2` cases.
:::

---

## 2. Layer 5 Prefix-Free `CandidateSuffixTrie`

`CandidateSuffixTrie` (`crates/synop-serve/src/exec/decision.rs`) compiles $K$ candidate token sequences $\{c_1, \dots, c_K\}$ into a compact arena-allocated trie (`Vec<TrieNode>`, root at index `0`) guaranteeing that every candidate terminates at a mutually exclusive leaf:

- **Strict construction (`from_candidates`)**: Rejects empty candidate lists, empty token sequences, duplicate sequences, and strict prefix overlaps.
- **EOS disambiguation (`from_candidates_with_eos`)**: Detects any candidate that is a strict prefix of another candidate in $O(\sum_k |c_k|)$ and appends `eos_token_id` so every candidate occupies a disjoint leaf.
- **Zero-extra-step single-token fast path (`is_single_token_all` / `score_single_token_logits`)**: When `max_depth() == 1`, computes exact full-vocabulary log-likelihoods in `f64`:
  $$\ell_k = \log P_{\text{vocab}}(t_k \mid \text{ctx}) = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$$
  followed by temperature-scaled candidate normalization $p_k = \operatorname{softmax}_k(\ell_k / T)$.
- **Shared-prefix multi-token factorization (`score_trie_log_probs`)**: Queries `node_log_probs(parent_idx, token_id)` **at most once per trie edge** (`unique_prefix_paths` / `internal_prefix_nodes` enumerate minimal non-root internal prefixes in BFS order) and accumulates exact root-to-leaf sums:
  $$\ell_k = \log P(c_k \mid \text{ctx}) = \sum_{d=1}^{|c_k|} \log P\!\left(c_{k,d} \mid \text{ctx},\, c_{k,<d}\right)$$
  Every output `CandidateScoreVector` reports `probabilities`, `log_probabilities`, `raw_log_likelihoods`, `best_index`, `confidence` ($\max_k p_k$), `margin` ($p_{(1)} - p_{(2)}$), Shannon `entropy` ($H(p) = -\sum_k p_k \ln p_k$), and `normalized_entropy` ($H(p) / \ln K \in [0, 1]$).

---

## 3. Typed `DecisionPrimitive`s & `DecisionRuntime`

Layer 5 binds candidate tries to strongly typed decision schemas (`DecisionPrimitive`) yielding structured `DecisionOutput` variants:

| Primitive Variant | Schema Inputs | Structured Output (`DecisionOutput`) | Key Statistics |
| :--- | :--- | :--- | :--- |
| **`Binary`** | `positive_label`, `negative_label`, `positive_tokens`, `negative_tokens` | `BinaryDecision` | `p_positive`, `p_negative`, `verdict` (`p_positive >= p_negative`), `chosen_label`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`Choice`** | `labels` ($K \ge 2$), `candidate_tokens` | `ChoiceDecision` | `best_index`, `best_label`, `probabilities`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`OrdinalScore`** | `levels: Vec<f64>` ($K \ge 2$, finite), `labels`, `candidate_tokens` | `OrdinalScoreDecision` | `level_probabilities`, `best_level`, `expected_score`, `score_variance`, `score_std`, plus `confidence`, `margin`, `entropy` |

For `OrdinalScore`, the expected value, variance, and dispersion standard deviation are computed directly from the calibrated level distribution:

$$\mathbb{E}[L] = \sum_{k=1}^{K} \ell_k \, p_k, \qquad \operatorname{Var}(L) = \sum_{k=1}^{K} p_k \left(\ell_k - \mathbb{E}[L]\right)^2, \qquad \sigma_L = \sqrt{\operatorname{Var}(L)}$$

`DecisionRuntime` composes `TemperatureScaler`, `EscalationPolicy`, and lock-free atomic `DecisionGateTelemetry` (`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`) behind three entrypoints: `evaluate_single_token`, `evaluate_trie`, and `evaluate_log_scores`.

---

## 4. Statistical Calibration & Damped Newton-Raphson `TemperatureScaler`

### Exact Multi-Class Calibration Metrics (`compute_calibration_metrics`)

Given held-out probability vectors $\{p_i\}_{i=1}^N$ and ground-truth labels $\{y_i\}_{i=1}^N$ partitioned into $M$ equal-width confidence bins $B_b = [b/M, (b+1)/M)$ (final bin closed at $1.0$):

$$\operatorname{ECE} = \sum_{b=1}^{M} \frac{|B_b|}{N} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|, \qquad \operatorname{MCE} = \max_{b:\, |B_b| > 0} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|$$

$$\operatorname{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} \left(p_{i,k} - \mathbf{1}[k = y_i]\right)^2, \qquad \operatorname{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \ln\!\left(\max(p_{i,y_i},\, 10^{-15})\right)$$

### Damped Newton-Raphson Temperature Scaling on $u = \ln T$

`TemperatureScaler::fit_from_logits` optimizes positive temperature $T = e^u$ (equivalently inverse temperature $\beta = e^{-u}$, clamped to $u \in [-10, 10]$) to minimize exact batch NLL:

$$\mathcal{L}(u) = \frac{1}{N} \sum_{i=1}^{N} \left(-\beta z_{i,y_i} + \operatorname{logsumexp}_k(\beta z_{i,k})\right)$$

Using analytical derivatives w.r.t. $u$ (with $p_{i,k} = \operatorname{softmax}_k(\beta z_{i,k})$ and random variable $Z_i \sim p_i$):

$$g(u) = \frac{d\mathcal{L}}{du} = \frac{1}{N} \sum_{i=1}^{N} \beta \left(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i]\right), \qquad F(u) = \frac{\beta^2}{N} \sum_{i=1}^{N} \operatorname{Var}_{p_i}(Z_i), \qquad H(u) = \frac{d^2\mathcal{L}}{du^2} = F(u) - g(u)$$

At each iteration, the optimizer uses a positive-definite curvature safeguard ($\kappa = H(u)$ if $H(u) > 10^{-8}$, else $\max(F(u), 10^{-6})$), clamps the Newton step $\Delta u = \operatorname{clamp}(-g/\kappa, -4, 4)$, and performs Armijo backtracking line search ($c_1 = 10^{-4}$) until $|g(u)| \le 10^{-10}$ or $|\Delta u| < 10^{-13}$.

---

## 5. Confidence-Bounded `EscalationPolicy`

`EscalationPolicy::evaluate` checks four orthogonal uncertainty criteria against a calibrated `DecisionOutput`:

| Threshold Field | Default | Violation Variant (`EscalationReason`) | C99 Flag Bit (`synop_c_serve.h`) |
| :--- | :---: | :--- | :--- |
| `min_confidence` | `0.70` | `LowConfidence` ($\max_k p_k < \tau_{\text{conf}}$) | `SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE` (`1 << 0`) |
| `min_margin` | `0.15` | `NarrowMargin` ($p_{(1)} - p_{(2)} < \tau_{\text{margin}}$) | `SYNOP_SERVE_ESCALATE_NARROW_MARGIN` (`1 << 1`) |
| `max_normalized_entropy` | `0.65` | `HighEntropy` ($H(p)/\ln K > \tau_{H}$) | `SYNOP_SERVE_ESCALATE_HIGH_ENTROPY` (`1 << 2`) |
| `max_ordinal_std` | `None` | `HighOrdinalDispersion` ($\sigma_L > \tau_{\sigma}$, ordinal only) | `SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION` (`1 << 3`) |

When zero criteria are violated, the gate emits `EscalationDecision::FastAccept`; otherwise it emits `EscalationDecision::EscalateSystem2` carrying every violated reason for downstream routing and telemetry.

---

## 6. Layer 6 RLCD: Proper Scoring Rules, Reference KL & Trie Backprop

Layer 6 (`crates/synop-framework/src/rl/calibrated_decision.rs`) trains calibrated decision policies directly over temperature-scaled candidate probabilities $p = \operatorname{softmax}(s / \tau)$ for either hard targets (`DecisionTarget::Hard(y)`) or simplex soft targets (`DecisionTarget::Soft(q)` where $q \in \Delta^{K-1}$).

### Strictly Proper Scoring Rules (`ProperScoringRule`)

| Variant | Formula | Exact Gradient Property |
| :--- | :--- | :--- |
| **`LogScore`** | $\mathcal{L}_{\text{log}} = -\sum_k q_k \ln p_k$ | $\partial \mathcal{L} / \partial u_i = (\sum_k q_k) p_i - q_i$ |
| **`BrierScore`** *(default)* | $\mathcal{L}_{\text{brier}} = \sum_k (p_k - q_k)^2$ | Bounded $[0, 2]$; exact softmax-Jacobian pull $J_p^\top (2(p - q))$ |
| **`SphericalScore`** | $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$ | Scale-normalized cosine score with exact softmax-Jacobian pull |
| **`CalibratedHybrid`** | $w_{\text{log}} \mathcal{L}_{\text{log}} + w_{\text{brier}} \mathcal{L}_{\text{brier}} + w_{\text{sph}} \mathcal{L}_{\text{sph}} + w_m \mathcal{L}_{\text{margin}}$ | Combines proper calibration with smooth listwise separation |

### Smooth Listwise Margin (`TreeListwiseMarginLoss`) & Frozen Reference KL Anchor

For target class $y$ among $K \ge 2$ candidates, let $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$ where $u_k = s_k / \tau$:

$$\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}\!\left(m + M_{-y} - u_y\right) = \ln\!\left(1 + \exp(m + M_{-y} - u_y)\right)$$

For soft targets $q$, the loss evaluates $\sum_{y: q_y > 0} q_y \mathcal{L}_{\text{margin}}(u, y)$.

When optional frozen reference scores $r$ are provided alongside `kl_coef` ($\beta_{\text{KL}} \ge 0$), both policy and reference scores share temperature $\tau$ so $\mathrm{KL}(p_\theta \| p_{\text{ref}}) = 0$ identically whenever $s = r + c\mathbf{1}$:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{scoring}} + \beta_{\text{KL}} \sum_{k=1}^{K} p_k \left(\ln p_k - \ln p_{\text{ref},k}\right), \qquad \frac{\partial \mathrm{KL}}{\partial u_j} = p_j \left((\ln p_j - \ln p_{\text{ref},j}) - \mathrm{KL}(p_\theta \| p_{\text{ref}})\right)$$

### Exact Trie-Edge Backpropagation (`tree_path_calibrated_step`)

For multi-token candidates sharing trie edges $e$ with edge log-probabilities $z_e$:

$$s_k = \sum_{e \in \operatorname{path}(k)} z_e \quad\Longrightarrow\quad \frac{\partial \mathcal{L}_{\text{total}}}{\partial z_e} = \sum_{k:\, e \in \operatorname{path}(k)} \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k}$$

Because every loss component is invariant to constant shifts $s \mapsto s + c\mathbf{1}$, $\sum_{k=1}^K \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k} = 0$, so any root prefix edge shared by all $K$ candidates receives exact `0.0` gradient automatically.

### Strictly Proper Bounded RL Reward (`rlcd_reward_from_outcome`)

For on-policy RLVR/RLCD rollout trainers (`GrpoTrainer`, `AgenticGrpoTrainer`), `rlcd_reward_from_outcome(probs, target_class, rule)` maps probabilities to bounded strictly proper rewards in $[0, 1]$ whose expected value under true distribution $q^*$ is uniquely maximized at $p = q^*$:

- `LogScore`: $1 + \ln(\max(p_y, 10^{-12})) / (-\ln 10^{-12})$
- `BrierScore`: $1 - \frac{1}{2}\sum_k (p_k - \mathbf{1}[k = y])^2$
- `SphericalScore`: $p_y / \|p\|_2$
- `CalibratedHybrid`: convex weight-normalized average of the proper terms (excluding margin so strict propriety is preserved).

---

## 7. End-to-End Flow & 7-Language Polyglot Call Matrix

```mermaid
sequenceDiagram
    autonumber
    participant Model as Policy / Serving Logits
    participant L5 as Layer 5 DecisionRuntime
    participant Gate as EscalationPolicy
    participant L6 as Layer 6 RLCD Objective

    Model->>L5: Context logits or trie edge log-probs
    L5->>L5: CandidateSuffixTrie + TemperatureScaler
    L5->>Gate: DecisionOutput (probs, margin, entropy)
    Gate-->>Model: FastAccept or EscalateSystem2
    Model->>L6: candidate_scores, ref_scores, target
    L6-->>Model: total_loss, d_logits / d_edge_log_probs, rlcd_reward
```

| Language | Layer 5 Decision Scoring & Calibration | Layer 5 Escalation Gate | Layer 6 RLCD Loss & Reward |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_serve::{CandidateSuffixTrie, DecisionPrimitive, DecisionRuntime, compute_calibration_metrics, TemperatureScaler::fit_from_logits}` | `EscalationPolicy::evaluate`, `DecisionGateTelemetry` | `synop_framework::{calibrated_decision_loss, tree_path_calibrated_step, rlcd_reward_from_outcome, evaluate_calibrated_batch}` |
| **Python** | `synop.serve.score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop.serve.evaluate_escalation_gate` | `synop.rl.calibrated_decision_loss`, `synop.rl.rlcd_reward` |
| **TypeScript** | `serve.scoreDecisionCandidates`, `serve.computeCalibrationMetrics`, `serve.fitTemperatureNewton` | `serve.evaluateEscalationGate` | `rl.calibratedDecisionLoss`, `rl.rlcdReward` |
| **C99** (`synop_c_*.h`) | `synop_serve_score_decision_candidates`, `synop_serve_compute_calibration_metrics`, `synop_serve_fit_temperature_newton` | `synop_serve_evaluate_escalation_gate` | `synop_rl_calibrated_decision_loss`, `synop_rl_rlcd_reward` |
| **C++20** (`synop/*.hpp`) | `synop::serve::score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop::serve::evaluate_escalation_gate` | `synop::rl::calibrated_decision_loss`, `synop::rl::rlcd_reward` |
| **C# / Unity** | P/Invoke over `synop_c_serve.h` (`SynopServeCalibrationMetrics`, `SynopServeDecisionSummary`) | P/Invoke over `synop_serve_evaluate_escalation_gate` (`SynopServeEscalationResult`) | P/Invoke over `synop_c_rl.h` (`SynopRlCalibratedLossResult`) |
| **Java 23 / KMP** | Panama FFM `MethodHandle` over `synop_c_serve.h` (`StructLayout` verified) | Panama FFM over `synop_serve_evaluate_escalation_gate` | Panama FFM over `synop_c_rl.h` (`SynopRlCalibratedLossResult`) |
| **Go (cgo)** | `synop.ScoreDecisionCandidates`, `synop.ComputeCalibrationMetrics`, `synop.FitTemperatureNewton` | `synop.EvaluateEscalationGate` | `synop.CalibratedDecisionLoss`, `synop.RlcdReward` |

:::details C99 ABI Fixed-Layout PODs & Rule Constants
| Symbol / Constant | Exact Size / Value | Header | Fields / Semantics |
| :--- | :---: | :--- | :--- |
| `SynopServeCalibrationMetrics` | `56 B` (`align 8`) | `synop_c_serve.h` | `sample_count`, `accuracy`, `mean_confidence`, `ece`, `mce`, `brier_score`, `nll` |
| `SynopServeDecisionSummary` | `48 B` (`align 8`) | `synop_c_serve.h` | `best_index`, `confidence`, `margin`, `entropy`, `normalized_entropy`, `expected_score` |
| `SynopServeEscalationResult` | `32 B` (`align 8`) | `synop_c_serve.h` | `fast_accepted`, `reason_bits`, `_pad[6]`, `confidence`, `margin`, `normalized_entropy` |
| `SynopRlCalibratedLossResult` | `80 B` (`align 8`) | `synop_c_rl.h` | `total_loss`, `scoring_loss`, `nll`, `brier`, `spherical`, `margin_loss`, `kl_anchor`, `confidence`, `predicted_class`, `is_correct`, `_pad0[7]` |
| `SYNOP_RL_SCORING_*` | `0..3` (`LOG`, `BRIER`, `SPHERICAL`, `HYBRID`) | `synop_c_rl.h` | `uint32_t` rule tag passed to `synop_rl_calibrated_decision_loss` and `synop_rl_rlcd_reward` |
| `SYNOP_SERVE_ESCALATE_*` | `1<<0 .. 1<<3` | `synop_c_serve.h` | Bitmask flags populated in `SynopServeEscalationResult.reason_bits` |
:::

---

**Related Guides**: [04 — Models & High-Throughput Serving](../guides/04-models-and-serving.md) · [05 — Universal RL & Post-Training](../guides/05-universal-rl-and-post-training.md) · [08 — Polyglot Interop & Engines](../guides/08-polyglot-interop-and-engines.md)
