//! Layer 6 Calibrated Decision Reinforcement Learning (`RLCD`) and Tree-Factorized
//! Listwise Losses with Frozen Reference KL Anchor.
//!
//! Provides 100% model-agnostic, strictly proper scoring objectives and exact analytical
//! gradients for multi-candidate decision policies, including multi-token candidate paths
//! over prefix-free tries:
//!
//! 1. **Strictly Proper Scoring Rules** ([`ProperScoringRule`]):
//!    - [`ProperScoringRule::LogScore`]: negative log-likelihood / cross-entropy
//!    - [`ProperScoringRule::BrierScore`]: squared probability error
//!    - [`ProperScoringRule::SphericalScore`]: negative normalized cosine/spherical score
//!    - [`ProperScoringRule::CalibratedHybrid`]: weighted combination of proper scoring rules
//!      with a `C^inf`-smooth listwise softplus margin ([`TreeListwiseMarginLoss`])
//! 2. **Frozen Reference KL Anchor**: exact `KL(p_theta || p_ref)` over candidate
//!    distributions with exact analytical gradient w.r.t. candidate scores.
//! 3. **Hard & Soft Probability Targets** ([`DecisionTarget`]): unified exact analytical
//!    gradients for one-hot outcomes and arbitrary simplex distributions `q in Delta^{K-1}`.
//! 4. **Tree-Factorized Multi-Token Paths** ([`tree_factorized_calibrated_loss`],
//!    [`tree_factorized_calibrated_soft_loss`], [`tree_path_calibrated_step`]): propagates
//!    exact scalar gradients `dL / ds_k` along every shared/leaf edge of a prefix-free trie.
//! 5. **Calibrated RL Reward Shaping & Batch Evaluation** ([`rlcd_reward_from_outcome`],
//!    [`evaluate_calibrated_batch`], [`evaluate_calibrated_soft_batch`]): strictly proper
//!    bounded rewards in `[0, 1]` and exact batch calibration statistics (`ECE`, `MCE`,
//!    `Brier`, `NLL`, `KL`, `accuracy`, `mean_confidence`).

use crate::core::config::{FrameworkError, FrameworkResult};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_f64_slice};

/// Lower probability floor used to bound log-score rewards while preserving strict
/// propriety across all non-negligible simplex distributions (`q_k >= 1e-12`).
const LOG_REWARD_FLOOR: f64 = 1e-12;

/// Tolerance for checking that a soft target probability distribution sums to `1.0`.
const SIMPLEX_SUM_TOL: f64 = 1e-6;

/// Strictly proper scoring rules (and calibrated margin hybrid) over categorical
/// candidate distributions `p = softmax(s / tau)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ProperScoringRule {
    /// Strictly proper negative log-likelihood / cross-entropy:
    /// `L = -sum_k q_k log p_k` (for hard target `y`: `-log p_y`).
    LogScore,
    /// Strictly proper Brier squared error:
    /// `L = sum_k (p_k - q_k)^2`.
    #[default]
    BrierScore,
    /// Strictly proper negative spherical score:
    /// `L = 1 - <q, p> / ||p||_2` (for hard target `y`: `1 - p_y / ||p||_2`).
    SphericalScore,
    /// Weighted combination of strictly proper scoring rules with a `C^inf`-smooth
    /// listwise softplus margin pushing `u_y - logsumexp_{k != y}(u_k) >= margin`.
    CalibratedHybrid {
        log_weight: f64,
        brier_weight: f64,
        spherical_weight: f64,
        margin_weight: f64,
        margin: f64,
    },
}

impl ProperScoringRule {
    /// Validates that all rule parameters are finite and non-negative.
    pub fn validate(&self) -> FrameworkResult<()> {
        if let Self::CalibratedHybrid {
            log_weight,
            brier_weight,
            spherical_weight,
            margin_weight,
            margin,
        } = *self
        {
            ensure_finite_f64("ProperScoringRule::log_weight", log_weight)?;
            ensure_finite_f64("ProperScoringRule::brier_weight", brier_weight)?;
            ensure_finite_f64("ProperScoringRule::spherical_weight", spherical_weight)?;
            ensure_finite_f64("ProperScoringRule::margin_weight", margin_weight)?;
            ensure_finite_f64("ProperScoringRule::margin", margin)?;
            if log_weight < 0.0
                || brier_weight < 0.0
                || spherical_weight < 0.0
                || margin_weight < 0.0
            {
                return Err(FrameworkError::InvalidConfig(
                    "CalibratedHybrid weights must be >= 0".to_owned(),
                ));
            }
            if margin < 0.0 {
                return Err(FrameworkError::InvalidConfig(
                    "CalibratedHybrid margin must be >= 0".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// Smooth (`C^inf`) listwise margin loss over temperature-scaled candidate logits `u`.
///
/// For a target candidate `y` among `K >= 2` candidates, defines the smooth maximum
/// competitor score `M_{-y} = logsumexp_{k != y}(u_k)` and evaluates:
/// `L_margin(u, y) = softplus(margin + M_{-y} - u_y) = log(1 + exp(margin + M_{-y} - u_y))`.
///
/// For a soft target distribution `q in Delta^{K-1}`, evaluates the expected smooth margin
/// loss `sum_{y: q_y > 0} q_y * L_margin(u, y)`. For `K == 1`, returns `0.0` loss and
/// `[0.0]` gradient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeListwiseMarginLoss {
    /// Target logit separation margin (`>= 0`).
    pub margin: f64,
}

impl Default for TreeListwiseMarginLoss {
    fn default() -> Self {
        Self { margin: 1.0 }
    }
}

impl TreeListwiseMarginLoss {
    /// Creates a new smooth listwise margin loss with the given `margin >= 0`.
    pub fn new(margin: f64) -> FrameworkResult<Self> {
        ensure_finite_f64("TreeListwiseMarginLoss::margin", margin)?;
        if margin < 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "TreeListwiseMarginLoss margin must be >= 0".to_owned(),
            ));
        }
        Ok(Self { margin })
    }

    /// Evaluates the smooth listwise margin loss and its exact gradient w.r.t.
    /// `scaled_logits` for a hard `target_class`.
    pub fn loss_and_grad(
        &self,
        scaled_logits: &[f64],
        target_class: usize,
    ) -> FrameworkResult<(f64, Vec<f64>)> {
        ensure_finite_f64("TreeListwiseMarginLoss::margin", self.margin)?;
        if self.margin < 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "TreeListwiseMarginLoss margin must be >= 0".to_owned(),
            ));
        }
        if scaled_logits.is_empty() {
            return Err(FrameworkError::EmptyBatch(
                "TreeListwiseMarginLoss::loss_and_grad",
            ));
        }
        if target_class >= scaled_logits.len() {
            return Err(FrameworkError::InvalidConfig(format!(
                "target_class {target_class} out of bounds for {} candidates",
                scaled_logits.len()
            )));
        }
        ensure_finite_f64_slice("TreeListwiseMarginLoss::scaled_logits", scaled_logits)?;
        Ok(self.hard_loss_and_grad_unchecked(scaled_logits, target_class))
    }

    /// Evaluates the expected smooth listwise margin loss and its exact gradient w.r.t.
    /// `scaled_logits` for a soft simplex target `target_probs`.
    pub fn soft_loss_and_grad(
        &self,
        scaled_logits: &[f64],
        target_probs: &[f64],
    ) -> FrameworkResult<(f64, Vec<f64>)> {
        ensure_finite_f64("TreeListwiseMarginLoss::margin", self.margin)?;
        if self.margin < 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "TreeListwiseMarginLoss margin must be >= 0".to_owned(),
            ));
        }
        if scaled_logits.is_empty() {
            return Err(FrameworkError::EmptyBatch(
                "TreeListwiseMarginLoss::soft_loss_and_grad",
            ));
        }
        ensure_finite_f64_slice("TreeListwiseMarginLoss::scaled_logits", scaled_logits)?;
        validate_soft_target(
            "TreeListwiseMarginLoss::target_probs",
            target_probs,
            scaled_logits.len(),
        )?;
        Ok(self.soft_loss_and_grad_unchecked(scaled_logits, target_probs))
    }

    fn hard_loss_and_grad_unchecked(
        &self,
        scaled_logits: &[f64],
        target_class: usize,
    ) -> (f64, Vec<f64>) {
        let k = scaled_logits.len();
        if k <= 1 {
            return (0.0, vec![0.0; k]);
        }
        let mut max_comp = f64::NEG_INFINITY;
        for (idx, &u) in scaled_logits.iter().enumerate() {
            if idx != target_class && u > max_comp {
                max_comp = u;
            }
        }
        let mut sum_exp = 0.0;
        for (idx, &u) in scaled_logits.iter().enumerate() {
            if idx != target_class {
                sum_exp += (u - max_comp).exp();
            }
        }
        let lse_comp = max_comp + sum_exp.ln();
        let violation = self.margin + lse_comp - scaled_logits[target_class];
        let (loss, sig) = softplus_and_sigmoid(violation);
        let inv_sum_exp = 1.0 / sum_exp;

        let mut grad = vec![0.0; k];
        for (idx, g) in grad.iter_mut().enumerate() {
            if idx == target_class {
                *g = -sig;
            } else {
                let w = (scaled_logits[idx] - max_comp).exp() * inv_sum_exp;
                *g = sig * w;
            }
        }
        (loss, grad)
    }

    fn soft_loss_and_grad_unchecked(
        &self,
        scaled_logits: &[f64],
        target_probs: &[f64],
    ) -> (f64, Vec<f64>) {
        let k = scaled_logits.len();
        if k <= 1 {
            return (0.0, vec![0.0; k]);
        }
        let mut total_loss = 0.0;
        let mut total_grad = vec![0.0; k];
        for (y, &qy) in target_probs.iter().enumerate() {
            if qy <= 0.0 {
                continue;
            }
            let (l_y, g_y) = self.hard_loss_and_grad_unchecked(scaled_logits, y);
            total_loss += qy * l_y;
            for (dst, &src) in total_grad.iter_mut().zip(g_y.iter()) {
                *dst += qy * src;
            }
        }
        (total_loss, total_grad)
    }
}

/// Configuration for a Layer 6 calibrated decision reinforcement learning objective (`RLCD`).
///
/// Both policy candidate scores `s` and optional frozen reference candidate scores `r`
/// are scaled by `1 / temperature` before softmax normalization (`p = softmax(s / tau)`,
/// `p_ref = softmax(r / tau)`), ensuring `KL(p || p_ref) == 0` identically whenever
/// `s == r + c * 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibratedDecisionObjective {
    /// Proper scoring rule (or calibrated hybrid with smooth listwise margin).
    pub rule: ProperScoringRule,
    /// Softmax temperature `tau > 0` applied to policy and reference candidate scores.
    pub temperature: f64,
    /// Weight `beta_kl >= 0` on `KL(p_theta || p_ref)` when reference scores are provided.
    pub kl_coef: f64,
    /// Number of equal-width confidence bins in `[0, 1]` used for ECE and MCE evaluation.
    pub ece_bins: usize,
}

impl Default for CalibratedDecisionObjective {
    fn default() -> Self {
        Self {
            rule: ProperScoringRule::BrierScore,
            temperature: 1.0,
            kl_coef: 0.0,
            ece_bins: 10,
        }
    }
}

impl CalibratedDecisionObjective {
    /// Creates an objective with the given proper scoring rule and unit temperature.
    pub fn new(rule: ProperScoringRule) -> Self {
        Self {
            rule,
            ..Self::default()
        }
    }

    /// Sets the softmax temperature `tau > 0`.
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = temperature;
        self
    }

    /// Sets the frozen reference KL anchor coefficient `beta_kl >= 0`.
    pub fn with_kl_coef(mut self, kl_coef: f64) -> Self {
        self.kl_coef = kl_coef;
        self
    }

    /// Sets the number of confidence histogram bins (`>= 1`) for batch calibration metrics.
    pub fn with_ece_bins(mut self, ece_bins: usize) -> Self {
        self.ece_bins = ece_bins;
        self
    }

    /// Validates all objective hyperparameters.
    pub fn validate(&self) -> FrameworkResult<()> {
        self.rule.validate()?;
        ensure_finite_f64("CalibratedDecisionObjective::temperature", self.temperature)?;
        if self.temperature <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "temperature must be finite and > 0, got {}",
                self.temperature
            )));
        }
        ensure_finite_f64("CalibratedDecisionObjective::kl_coef", self.kl_coef)?;
        if self.kl_coef < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "kl_coef must be finite and >= 0, got {}",
                self.kl_coef
            )));
        }
        if self.ece_bins == 0 {
            return Err(FrameworkError::InvalidConfig(
                "ece_bins must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Target specification for a calibrated decision loss: either a hard class index or
/// an arbitrary soft probability distribution on the simplex `Delta^{K-1}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecisionTarget<'a> {
    /// One-hot ground-truth class index `y in 0..K`.
    Hard(usize),
    /// Soft target probability distribution `q in Delta^{K-1}` (length `K`, `q_k >= 0`, `sum q_k = 1`).
    Soft(&'a [f64]),
}

/// Output of a single calibrated decision loss evaluation over `K` candidates.
///
/// Exact loss decomposition:
/// - `scoring_loss`:
///   - `LogScore`: `nll`
///   - `BrierScore`: `brier`
///   - `SphericalScore`: `spherical`
///   - `CalibratedHybrid`: `log_weight * nll + brier_weight * brier + spherical_weight * spherical + margin_weight * margin_loss`
/// - `total_loss = scoring_loss + kl_coef * kl_anchor`
/// - `d_logits[k] = d(total_loss) / d(s_k)` (exact analytical gradient w.r.t. candidate total score `s_k`,
///   propagating directly as the exact scalar weight `dL / d log P(tok_e | prefix)` along every edge of
///   candidate `k`'s path in a prefix-free trie).
#[derive(Debug, Clone, PartialEq)]
pub struct CalibratedDecisionLossOutput {
    pub total_loss: f64,
    pub scoring_loss: f64,
    pub nll: f64,
    pub brier: f64,
    pub spherical: f64,
    pub margin_loss: f64,
    pub kl_anchor: f64,
    pub probs: Vec<f64>,
    pub d_logits: Vec<f64>,
    pub predicted_class: usize,
    pub confidence: f64,
    pub is_correct: bool,
}

/// Output of a full tree-factorized multi-token decision step over prefix-free trie edges.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibratedDecisionStepOutput {
    /// Candidate-level calibrated loss, probabilities, and `dL / ds_k` gradients.
    pub loss: CalibratedDecisionLossOutput,
    /// Aggregated candidate path scores `s_k = sum_{e in path(k)} z_e`.
    pub candidate_scores: Vec<f64>,
    /// Exact analytical per-edge gradient `dL / dz_e = sum_{k: e in path(k)} d_logits[k]`.
    pub d_edge_log_probs: Vec<f64>,
}

/// Aggregate loss and statistical calibration metrics over a batch of decision instances.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchCalibrationStats {
    pub count: usize,
    pub mean_loss: f64,
    pub mean_scoring_loss: f64,
    pub mean_nll: f64,
    pub mean_brier: f64,
    pub mean_margin_loss: f64,
    pub mean_kl: f64,
    pub accuracy: f64,
    pub ece: f64,
    pub mce: f64,
    pub mean_confidence: f64,
}

#[inline]
fn softplus_and_sigmoid(x: f64) -> (f64, f64) {
    if x >= 0.0 {
        let e = (-x).exp();
        (x + e.ln_1p(), 1.0 / (1.0 + e))
    } else {
        let e = x.exp();
        (e.ln_1p(), e / (1.0 + e))
    }
}

fn log_softmax_and_probs(scaled_logits: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let max_u = scaled_logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum_exp = 0.0;
    for &u in scaled_logits {
        sum_exp += (u - max_u).exp();
    }
    let log_z = max_u + sum_exp.ln();
    let mut log_probs = Vec::with_capacity(scaled_logits.len());
    let mut probs = Vec::with_capacity(scaled_logits.len());
    for &u in scaled_logits {
        let lp = u - log_z;
        log_probs.push(lp);
        probs.push(lp.exp());
    }
    (log_probs, probs)
}

#[inline]
fn apply_softmax_jacobian(probs: &[f64], d_probs: &[f64]) -> Vec<f64> {
    let dot: f64 = probs
        .iter()
        .zip(d_probs.iter())
        .map(|(&p, &g)| p * g)
        .sum();
    probs
        .iter()
        .zip(d_probs.iter())
        .map(|(&p, &g)| p * (g - dot))
        .collect()
}

#[inline]
fn argmax_slice(xs: &[f64]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = xs[0];
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

fn validate_soft_target(ctx: &str, target_probs: &[f64], expected_len: usize) -> FrameworkResult<f64> {
    if target_probs.len() != expected_len {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{expected_len} target probabilities"),
            actual: format!("{}", target_probs.len()),
        });
    }
    ensure_finite_f64_slice(ctx, target_probs)?;
    let mut sum = 0.0;
    for (i, &q) in target_probs.iter().enumerate() {
        if q < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "{ctx}: negative probability {q} at index {i}"
            )));
        }
        sum += q;
    }
    if (sum - 1.0).abs() > SIMPLEX_SUM_TOL {
        return Err(FrameworkError::InvalidConfig(format!(
            "{ctx}: target probabilities must sum to 1.0 (got {sum})"
        )));
    }
    Ok(sum)
}

fn validate_calibrated_output(
    ctx: &str,
    out: CalibratedDecisionLossOutput,
) -> FrameworkResult<CalibratedDecisionLossOutput> {
    ensure_finite_f64(&format!("{ctx}::total_loss"), out.total_loss)?;
    ensure_finite_f64(&format!("{ctx}::scoring_loss"), out.scoring_loss)?;
    ensure_finite_f64(&format!("{ctx}::nll"), out.nll)?;
    ensure_finite_f64(&format!("{ctx}::brier"), out.brier)?;
    ensure_finite_f64(&format!("{ctx}::spherical"), out.spherical)?;
    ensure_finite_f64(&format!("{ctx}::margin_loss"), out.margin_loss)?;
    ensure_finite_f64(&format!("{ctx}::kl_anchor"), out.kl_anchor)?;
    ensure_finite_f64(&format!("{ctx}::confidence"), out.confidence)?;
    ensure_finite_f64_slice(&format!("{ctx}::probs"), &out.probs)?;
    ensure_finite_f64_slice(&format!("{ctx}::d_logits"), &out.d_logits)?;
    Ok(out)
}

/// Unified calibrated decision loss kernel supporting hard or soft targets, proper scoring
/// rules, smooth listwise margins, temperature scaling, and frozen reference KL anchoring.
pub fn calibrated_decision_loss(
    candidate_scores: &[f64],
    ref_candidate_scores: Option<&[f64]>,
    target: DecisionTarget<'_>,
    objective: &CalibratedDecisionObjective,
) -> FrameworkResult<CalibratedDecisionLossOutput> {
    const CTX: &str = "tree_factorized_calibrated_loss";
    objective.validate()?;
    let k = candidate_scores.len();
    if k == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    ensure_finite_f64_slice(&format!("{CTX}::candidate_scores"), candidate_scores)?;
    if let Some(ref_scores) = ref_candidate_scores {
        if ref_scores.len() != k {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{k} reference candidate scores"),
                actual: format!("{}", ref_scores.len()),
            });
        }
        ensure_finite_f64_slice(&format!("{CTX}::ref_candidate_scores"), ref_scores)?;
    }

    let (q_sum, target_top_class) = match target {
        DecisionTarget::Hard(y) => {
            if y >= k {
                return Err(FrameworkError::InvalidConfig(format!(
                    "target_class {y} out of bounds for {k} candidates"
                )));
            }
            (1.0, y)
        }
        DecisionTarget::Soft(q) => {
            let s = validate_soft_target(&format!("{CTX}::target_probs"), q, k)?;
            (s, argmax_slice(q))
        }
    };

    let inv_tau = 1.0 / objective.temperature;
    let scaled_logits: Vec<f64> = candidate_scores.iter().map(|&s| s * inv_tau).collect();
    let (log_probs, probs) = log_softmax_and_probs(&scaled_logits);

    // Helper closure reading q_i for hard or soft targets without allocating a one-hot vector.
    let q_at = |idx: usize| -> f64 {
        match target {
            DecisionTarget::Hard(y) => {
                if idx == y {
                    1.0
                } else {
                    0.0
                }
            }
            DecisionTarget::Soft(q) => q[idx],
        }
    };

    // 1. Negative log-likelihood / cross-entropy: L_log = -sum_k q_k log p_k.
    let nll = match target {
        DecisionTarget::Hard(y) => -log_probs[y],
        DecisionTarget::Soft(q) => {
            let mut acc = 0.0;
            for (&qk, &lp) in q.iter().zip(log_probs.iter()) {
                if qk > 0.0 {
                    acc -= qk * lp;
                }
            }
            acc
        }
    };

    // 2. Brier score: L_brier = sum_k (p_k - q_k)^2.
    let mut brier = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        let diff = p - q_at(i);
        brier += diff * diff;
    }

    // 3. Negative spherical score: L_sph = 1 - <q, p> / ||p||_2.
    let sq_norm: f64 = probs.iter().map(|&p| p * p).sum();
    let p_norm = sq_norm.sqrt();
    let inv_norm = 1.0 / p_norm;
    let mut dot_qp = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        let qi = q_at(i);
        if qi > 0.0 {
            dot_qp += qi * p;
        }
    }
    let alpha = dot_qp * inv_norm;
    let spherical = 1.0 - alpha;

    // 4. Scoring loss and exact analytical gradient w.r.t. scaled logits u = s / tau.
    let mut d_u = vec![0.0; k];
    let (scoring_loss, margin_loss) = match objective.rule {
        ProperScoringRule::LogScore => {
            for i in 0..k {
                d_u[i] = q_sum * probs[i] - q_at(i);
            }
            (nll, 0.0)
        }
        ProperScoringRule::BrierScore => {
            let d_p: Vec<f64> = (0..k).map(|i| 2.0 * (probs[i] - q_at(i))).collect();
            d_u = apply_softmax_jacobian(&probs, &d_p);
            (brier, 0.0)
        }
        ProperScoringRule::SphericalScore => {
            // d(-<q, p> / S) / dp_i = -(q_i - alpha * r_i) / S, where r_i = p_i / S.
            let d_p: Vec<f64> = (0..k)
                .map(|i| {
                    let r_i = probs[i] * inv_norm;
                    -(q_at(i) - alpha * r_i) * inv_norm
                })
                .collect();
            d_u = apply_softmax_jacobian(&probs, &d_p);
            (spherical, 0.0)
        }
        ProperScoringRule::CalibratedHybrid {
            log_weight,
            brier_weight,
            spherical_weight,
            margin_weight,
            margin,
        } => {
            if log_weight > 0.0 {
                for i in 0..k {
                    d_u[i] += log_weight * (q_sum * probs[i] - q_at(i));
                }
            }
            if brier_weight > 0.0 || spherical_weight > 0.0 {
                let d_p: Vec<f64> = (0..k)
                    .map(|i| {
                        let qi = q_at(i);
                        let mut g = 0.0;
                        if brier_weight > 0.0 {
                            g += brier_weight * 2.0 * (probs[i] - qi);
                        }
                        if spherical_weight > 0.0 {
                            let r_i = probs[i] * inv_norm;
                            g += spherical_weight * (-(qi - alpha * r_i) * inv_norm);
                        }
                        g
                    })
                    .collect();
                let d_u_prob = apply_softmax_jacobian(&probs, &d_p);
                for (dst, &src) in d_u.iter_mut().zip(d_u_prob.iter()) {
                    *dst += src;
                }
            }
            let margin_kernel = TreeListwiseMarginLoss { margin };
            let (m_loss, m_grad) = match target {
                DecisionTarget::Hard(y) => {
                    margin_kernel.hard_loss_and_grad_unchecked(&scaled_logits, y)
                }
                DecisionTarget::Soft(q) => {
                    margin_kernel.soft_loss_and_grad_unchecked(&scaled_logits, q)
                }
            };
            if margin_weight > 0.0 {
                for (dst, &src) in d_u.iter_mut().zip(m_grad.iter()) {
                    *dst += margin_weight * src;
                }
            }
            let combined = log_weight * nll
                + brier_weight * brier
                + spherical_weight * spherical
                + margin_weight * m_loss;
            (combined, m_loss)
        }
    };

    // 5. Frozen reference policy KL anchor: KL(p_theta || p_ref) = sum_k p_k (log p_k - log p_ref_k).
    let kl_anchor = if let Some(ref_scores) = ref_candidate_scores {
        let ref_scaled: Vec<f64> = ref_scores.iter().map(|&r| r * inv_tau).collect();
        let (log_p_ref, _) = log_softmax_and_probs(&ref_scaled);
        let mut kl_raw = 0.0;
        for i in 0..k {
            if probs[i] > 0.0 {
                kl_raw += probs[i] * (log_probs[i] - log_p_ref[i]);
            }
        }
        if objective.kl_coef > 0.0 {
            for i in 0..k {
                if probs[i] > 0.0 {
                    // dKL / du_j = p_j * ((log p_j - log p_ref_j) - KL(p || p_ref))
                    let d_kl_j = probs[i] * ((log_probs[i] - log_p_ref[i]) - kl_raw);
                    d_u[i] += objective.kl_coef * d_kl_j;
                }
            }
        }
        kl_raw.max(0.0)
    } else {
        0.0
    };

    let total_loss = scoring_loss + objective.kl_coef * kl_anchor;
    let d_logits: Vec<f64> = d_u.into_iter().map(|g| g * inv_tau).collect();

    let predicted_class = argmax_slice(&probs);
    let confidence = probs[predicted_class];
    let is_correct = predicted_class == target_top_class;

    validate_calibrated_output(
        CTX,
        CalibratedDecisionLossOutput {
            total_loss,
            scoring_loss,
            nll,
            brier,
            spherical,
            margin_loss,
            kl_anchor,
            probs,
            d_logits,
            predicted_class,
            confidence,
            is_correct,
        },
    )
}

/// Tree-factorized calibrated decision loss over candidate total path log-scores
/// `s_k = sum_{e in path(k)} z_e` with a hard ground-truth `target_class`.
///
/// The returned `d_logits[k] = d(total_loss) / d(s_k)` propagates identically as the exact
/// per-edge scalar gradient weight `dL / d log P(tok_e | prefix)` along every edge of
/// candidate `k`'s path in the prefix-free trie.
pub fn tree_factorized_calibrated_loss(
    candidate_scores: &[f64],
    ref_candidate_scores: Option<&[f64]>,
    target_class: usize,
    objective: &CalibratedDecisionObjective,
) -> FrameworkResult<CalibratedDecisionLossOutput> {
    calibrated_decision_loss(
        candidate_scores,
        ref_candidate_scores,
        DecisionTarget::Hard(target_class),
        objective,
    )
}

/// Tree-factorized calibrated decision loss over candidate total path log-scores
/// `s_k = sum_{e in path(k)} z_e` with a soft target probability distribution
/// `target_probs in Delta^{K-1}` (for calibrated distillation, ordinal smoothing, or
/// probabilistic verifier targets).
pub fn tree_factorized_calibrated_soft_loss(
    candidate_scores: &[f64],
    ref_candidate_scores: Option<&[f64]>,
    target_probs: &[f64],
    objective: &CalibratedDecisionObjective,
) -> FrameworkResult<CalibratedDecisionLossOutput> {
    calibrated_decision_loss(
        candidate_scores,
        ref_candidate_scores,
        DecisionTarget::Soft(target_probs),
        objective,
    )
}

/// Full tree-factorized multi-token decision step over prefix-free trie edges.
///
/// Computes candidate path totals `s_k = sum_{e in path(k)} edge_log_probs[e]` (and
/// optional reference totals `r_k = sum_{e in path(k)} ref_edge_log_probs[e]`), evaluates
/// [`calibrated_decision_loss`], and backpropagates exact edge gradients
/// `d_edge_log_probs[e] = sum_{k: e in path(k)} d_logits[k]`.
///
/// Any root prefix edge shared by all candidates automatically receives exact `0.0`
/// gradient because `sum_k d_logits[k] == 0`.
pub fn tree_path_calibrated_step<P: AsRef<[usize]>>(
    edge_log_probs: &[f64],
    ref_edge_log_probs: Option<&[f64]>,
    candidate_paths: &[P],
    target: DecisionTarget<'_>,
    objective: &CalibratedDecisionObjective,
) -> FrameworkResult<CalibratedDecisionStepOutput> {
    const CTX: &str = "tree_path_calibrated_step";
    let num_edges = edge_log_probs.len();
    if num_edges == 0 || candidate_paths.is_empty() {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    ensure_finite_f64_slice(&format!("{CTX}::edge_log_probs"), edge_log_probs)?;
    if let Some(ref_edges) = ref_edge_log_probs {
        if ref_edges.len() != num_edges {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{num_edges} reference edge log-probs"),
                actual: format!("{}", ref_edges.len()),
            });
        }
        ensure_finite_f64_slice(&format!("{CTX}::ref_edge_log_probs"), ref_edges)?;
    }

    let k = candidate_paths.len();
    let mut candidate_scores = Vec::with_capacity(k);
    let mut ref_scores_buf = ref_edge_log_probs.map(|_| Vec::with_capacity(k));

    for (cand_idx, path) in candidate_paths.iter().enumerate() {
        let edges = path.as_ref();
        let mut s_k = 0.0;
        let mut r_k = 0.0;
        for &e in edges {
            if e >= num_edges {
                return Err(FrameworkError::InvalidConfig(format!(
                    "{CTX}: candidate {cand_idx} references edge index {e} >= {num_edges}"
                )));
            }
            s_k += edge_log_probs[e];
            if let Some(ref_edges) = ref_edge_log_probs {
                r_k += ref_edges[e];
            }
        }
        candidate_scores.push(s_k);
        if let Some(ref mut buf) = ref_scores_buf {
            buf.push(r_k);
        }
    }

    let loss = calibrated_decision_loss(
        &candidate_scores,
        ref_scores_buf.as_deref(),
        target,
        objective,
    )?;

    let mut d_edge_log_probs = vec![0.0; num_edges];
    for (cand_idx, path) in candidate_paths.iter().enumerate() {
        let g_k = loss.d_logits[cand_idx];
        for &e in path.as_ref() {
            d_edge_log_probs[e] += g_k;
        }
    }
    ensure_finite_f64_slice(&format!("{CTX}::d_edge_log_probs"), &d_edge_log_probs)?;

    Ok(CalibratedDecisionStepOutput {
        loss,
        candidate_scores,
        d_edge_log_probs,
    })
}

/// Strictly proper bounded reward signal in `[0.0, 1.0]` for on-policy RLVR/RLCD loops.
///
/// For any true categorical outcome distribution `q*`, maximizing expected reward
/// `E_{Y ~ q*}[rlcd_reward_from_outcome(p, Y, rule)]` uniquely recovers truthful
/// statistical calibration `p == q*`:
/// - `LogScore`: `1 + ln(max(p_y, 1e-12)) / (-ln(1e-12))` in `[0, 1]`
/// - `BrierScore`: `1 - 0.5 * sum_k (p_k - 1[k == y])^2` in `[0, 1]`
/// - `SphericalScore`: `p_y / ||p||_2` in `[0, 1]`
/// - `CalibratedHybrid`: convex combination of the strictly proper scoring rewards above
///   (excluding the margin term so strict propriety is strictly preserved).
///
/// Returns `0.0` cleanly if `probs` is empty, `target_class` is out of bounds, or any
/// entry is non-finite or negative.
pub fn rlcd_reward_from_outcome(
    probs: &[f64],
    target_class: usize,
    rule: ProperScoringRule,
) -> f64 {
    if probs.is_empty() || target_class >= probs.len() {
        return 0.0;
    }
    let mut sum = 0.0;
    for &p in probs {
        if !p.is_finite() || p < 0.0 {
            return 0.0;
        }
        sum += p;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return 0.0;
    }
    let inv_sum = 1.0 / sum;
    let p_y = (probs[target_class] * inv_sum).clamp(0.0, 1.0);
    let mut sq_norm = 0.0;
    for &p in probs {
        let pn = p * inv_sum;
        sq_norm += pn * pn;
    }
    let norm = sq_norm.sqrt();

    let log_reward = || -> f64 {
        let denom = -LOG_REWARD_FLOOR.ln();
        (1.0 + p_y.max(LOG_REWARD_FLOOR).ln() / denom).clamp(0.0, 1.0)
    };
    let brier_reward = || -> f64 {
        // Brier(p, e_y) = ||p||_2^2 - 2 p_y + 1 in [0, 2]
        let brier = (sq_norm - 2.0 * p_y + 1.0).max(0.0);
        (1.0 - 0.5 * brier).clamp(0.0, 1.0)
    };
    let spherical_reward = || -> f64 {
        if norm > 0.0 {
            (p_y / norm).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };

    match rule {
        ProperScoringRule::LogScore => log_reward(),
        ProperScoringRule::BrierScore => brier_reward(),
        ProperScoringRule::SphericalScore => spherical_reward(),
        ProperScoringRule::CalibratedHybrid {
            log_weight,
            brier_weight,
            spherical_weight,
            ..
        } => {
            if !log_weight.is_finite()
                || !brier_weight.is_finite()
                || !spherical_weight.is_finite()
                || log_weight < 0.0
                || brier_weight < 0.0
                || spherical_weight < 0.0
            {
                return 0.0;
            }
            let w_sum = log_weight + brier_weight + spherical_weight;
            if w_sum > 0.0 {
                let mut acc = 0.0;
                if log_weight > 0.0 {
                    acc += log_weight * log_reward();
                }
                if brier_weight > 0.0 {
                    acc += brier_weight * brier_reward();
                }
                if spherical_weight > 0.0 {
                    acc += spherical_weight * spherical_reward();
                }
                (acc / w_sum).clamp(0.0, 1.0)
            } else {
                brier_reward()
            }
        }
    }
}

fn aggregate_batch_calibration_stats(
    ctx: &'static str,
    outputs: &[CalibratedDecisionLossOutput],
    ece_bins: usize,
) -> FrameworkResult<BatchCalibrationStats> {
    let n = outputs.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch(ctx));
    }
    let inv_n = 1.0 / (n as f64);

    let mut loss_sum = 0.0;
    let mut scoring_sum = 0.0;
    let mut nll_sum = 0.0;
    let mut brier_sum = 0.0;
    let mut margin_sum = 0.0;
    let mut kl_sum = 0.0;
    let mut correct_count = 0usize;
    let mut conf_sum = 0.0;

    let mut bin_counts = vec![0usize; ece_bins];
    let mut bin_conf_sum = vec![0.0f64; ece_bins];
    let mut bin_acc_sum = vec![0.0f64; ece_bins];

    for out in outputs {
        loss_sum += out.total_loss;
        scoring_sum += out.scoring_loss;
        nll_sum += out.nll;
        brier_sum += out.brier;
        margin_sum += out.margin_loss;
        kl_sum += out.kl_anchor;
        let acc_i = if out.is_correct {
            correct_count += 1;
            1.0
        } else {
            0.0
        };
        let conf_i = out.confidence.clamp(0.0, 1.0);
        conf_sum += conf_i;

        let bin = ((conf_i * (ece_bins as f64)).floor() as usize).min(ece_bins - 1);
        bin_counts[bin] += 1;
        bin_conf_sum[bin] += conf_i;
        bin_acc_sum[bin] += acc_i;
    }

    let mut ece = 0.0;
    let mut mce = 0.0f64;
    for b in 0..ece_bins {
        let c = bin_counts[b];
        if c > 0 {
            let inv_c = 1.0 / (c as f64);
            let gap = (bin_acc_sum[b] * inv_c - bin_conf_sum[b] * inv_c).abs();
            ece += (c as f64) * inv_n * gap;
            if gap > mce {
                mce = gap;
            }
        }
    }

    let stats = BatchCalibrationStats {
        count: n,
        mean_loss: ensure_finite_f64(&format!("{ctx}::mean_loss"), loss_sum * inv_n)?,
        mean_scoring_loss: ensure_finite_f64(
            &format!("{ctx}::mean_scoring_loss"),
            scoring_sum * inv_n,
        )?,
        mean_nll: ensure_finite_f64(&format!("{ctx}::mean_nll"), nll_sum * inv_n)?,
        mean_brier: ensure_finite_f64(&format!("{ctx}::mean_brier"), brier_sum * inv_n)?,
        mean_margin_loss: ensure_finite_f64(
            &format!("{ctx}::mean_margin_loss"),
            margin_sum * inv_n,
        )?,
        mean_kl: ensure_finite_f64(&format!("{ctx}::mean_kl"), kl_sum * inv_n)?,
        accuracy: ensure_finite_f64(
            &format!("{ctx}::accuracy"),
            (correct_count as f64) * inv_n,
        )?,
        ece: ensure_finite_f64(&format!("{ctx}::ece"), ece)?,
        mce: ensure_finite_f64(&format!("{ctx}::mce"), mce)?,
        mean_confidence: ensure_finite_f64(&format!("{ctx}::mean_confidence"), conf_sum * inv_n)?,
    };
    Ok(stats)
}

/// Evaluates a batch of candidate logit vectors with hard class targets and computes
/// per-sample losses/gradients along with exact batch calibration statistics (`ECE`,
/// `MCE`, `Brier`, `NLL`, `KL`, `accuracy`, `mean_confidence`).
///
/// Supports variable candidate counts across batch elements (e.g., variable-fanout
/// decision tries), provided each `ref_logits_batch[i]` matches `logits_batch[i].len()`.
pub fn evaluate_calibrated_batch<L: AsRef<[f64]>>(
    logits_batch: &[L],
    ref_logits_batch: Option<&[L]>,
    targets: &[usize],
    cfg: &CalibratedDecisionObjective,
) -> FrameworkResult<(Vec<CalibratedDecisionLossOutput>, BatchCalibrationStats)> {
    const CTX: &str = "evaluate_calibrated_batch";
    cfg.validate()?;
    let n = logits_batch.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    if targets.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} targets"),
            actual: format!("{}", targets.len()),
        });
    }
    if let Some(ref_batch) = ref_logits_batch {
        if ref_batch.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{n} reference logit rows"),
                actual: format!("{}", ref_batch.len()),
            });
        }
    }

    let mut outputs = Vec::with_capacity(n);
    for i in 0..n {
        let ref_row = ref_logits_batch.map(|rb| rb[i].as_ref());
        let out = tree_factorized_calibrated_loss(
            logits_batch[i].as_ref(),
            ref_row,
            targets[i],
            cfg,
        )?;
        outputs.push(out);
    }

    let stats = aggregate_batch_calibration_stats(CTX, &outputs, cfg.ece_bins)?;
    Ok((outputs, stats))
}

/// Evaluates a batch of candidate logit vectors against soft probability target
/// distributions `q_i in Delta^{K_i - 1}` and computes aggregate calibration statistics.
pub fn evaluate_calibrated_soft_batch<L: AsRef<[f64]>, Q: AsRef<[f64]>>(
    logits_batch: &[L],
    ref_logits_batch: Option<&[L]>,
    target_probs_batch: &[Q],
    cfg: &CalibratedDecisionObjective,
) -> FrameworkResult<(Vec<CalibratedDecisionLossOutput>, BatchCalibrationStats)> {
    const CTX: &str = "evaluate_calibrated_soft_batch";
    cfg.validate()?;
    let n = logits_batch.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    if target_probs_batch.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} soft target rows"),
            actual: format!("{}", target_probs_batch.len()),
        });
    }
    if let Some(ref_batch) = ref_logits_batch {
        if ref_batch.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{n} reference logit rows"),
                actual: format!("{}", ref_batch.len()),
            });
        }
    }

    let mut outputs = Vec::with_capacity(n);
    for i in 0..n {
        let ref_row = ref_logits_batch.map(|rb| rb[i].as_ref());
        let out = tree_factorized_calibrated_soft_loss(
            logits_batch[i].as_ref(),
            ref_row,
            target_probs_batch[i].as_ref(),
            cfg,
        )?;
        outputs.push(out);
    }

    let stats = aggregate_batch_calibration_stats(CTX, &outputs, cfg.ece_bins)?;
    Ok((outputs, stats))
}
