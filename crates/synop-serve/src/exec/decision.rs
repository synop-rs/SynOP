//! Layer 5 Calibrated Decision Runtime (`exec::decision`):
//!
//! Model-agnostic, zero-verbalization-tax decision evaluation, statistical calibration,
//! and confidence-bounded System-1 -> System-2 escalation gating:
//! - [`CandidateSuffixTrie`]: compact arena-allocated prefix-free token trie supporting
//!   zero-extra-step single-token logit scoring, shared-prefix deduplication, optional EOS
//!   disambiguation, and exact tree-factorized multi-token log-probability summation.
//! - [`DecisionPrimitive`] & [`DecisionOutput`]: strongly typed `Binary`, `Choice`, and
//!   `OrdinalScore` decision primitives with exact normalized distributions, confidence,
//!   margin, Shannon entropy, and ordinal expected score / variance.
//! - [`CalibrationMetrics`] & [`TemperatureScaler`]: exact multi-class ECE, MCE, Brier
//!   score, NLL, and damped Newton-Raphson temperature optimization on `u = ln(T)` with
//!   analytical first/second derivatives and Armijo backtracking line search.
//! - [`EscalationPolicy`], [`EscalationDecision`], [`DecisionGateTelemetry`], and
//!   [`DecisionRuntime`]: confidence/margin/entropy/dispersion gating with lock-free
//!   atomic telemetry counters.
//!
//! Pure inference runtime: zero training loops, zero external crates, zero Layer 6 imports,
//! and zero model-family assumptions.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::core::sched::{ServeError, ServeResult};

const LOG_PROB_EPS: f64 = 1e-15;
const LOG_TEMP_MIN: f64 = -10.0;
const LOG_TEMP_MAX: f64 = 10.0;

// ============================================================================
// Numerically Stable Math Primitives
// ============================================================================

#[inline]
fn validate_temperature(temperature: f64) -> ServeResult<()> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(ServeError::InvalidConfig {
            reason: "temperature must be finite and strictly positive",
        });
    }
    Ok(())
}

/// Computes `log(sum_i exp(x_i))` in `f64` with max-shift stability.
/// Rejects empty slices, `NaN`, `+inf`, or all-`-inf` slices.
fn log_sum_exp_f64(values: &[f64]) -> ServeResult<f64> {
    if values.is_empty() {
        return Err(ServeError::InvalidConfig {
            reason: "cannot compute log-sum-exp of empty slice",
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() || v == f64::INFINITY {
            return Err(ServeError::InvalidConfig {
                reason: "logits or log-scores must not contain NaN or +inf",
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return Err(ServeError::InvalidConfig {
            reason: "at least one candidate must have finite log-score",
        });
    }
    let mut sum_exp = 0.0_f64;
    for &v in values {
        if v.is_finite() {
            sum_exp += (v - max_val).exp();
        }
    }
    Ok(max_val + sum_exp.ln())
}

/// Computes `log(sum_i exp(x_i))` over an `f32` logit slice promoted to `f64`.
fn log_sum_exp_f32_as_f64(values: &[f32]) -> ServeResult<f64> {
    if values.is_empty() {
        return Err(ServeError::InvalidConfig {
            reason: "logits slice must be non-empty",
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v_raw in values {
        let v = v_raw as f64;
        if v.is_nan() || v == f64::INFINITY {
            return Err(ServeError::InvalidConfig {
                reason: "logits must not contain NaN or +inf",
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return Err(ServeError::InvalidConfig {
            reason: "logits slice contains no finite entries",
        });
    }
    let mut sum_exp = 0.0_f64;
    for &v_raw in values {
        let v = v_raw as f64;
        if v.is_finite() {
            sum_exp += (v - max_val).exp();
        }
    }
    Ok(max_val + sum_exp.ln())
}

/// Computes top-1 index, confidence, top1-top2 margin, Shannon entropy (nats),
/// and normalized entropy in `[0, 1]`.
fn summarize_distribution(probabilities: &[f64]) -> (usize, f64, f64, f64, f64) {
    debug_assert!(!probabilities.is_empty());
    let mut best_index = 0usize;
    let mut best_prob = probabilities[0];
    for (idx, &p) in probabilities.iter().enumerate().skip(1) {
        if p > best_prob {
            best_prob = p;
            best_index = idx;
        }
    }

    let margin = if probabilities.len() == 1 {
        1.0
    } else {
        let mut second_prob = 0.0_f64;
        for (idx, &p) in probabilities.iter().enumerate() {
            if idx != best_index && p > second_prob {
                second_prob = p;
            }
        }
        (best_prob - second_prob).max(0.0)
    };

    let mut entropy = 0.0_f64;
    for &p in probabilities {
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }
    if entropy < 0.0 {
        entropy = 0.0;
    }

    let normalized_entropy = if probabilities.len() <= 1 {
        0.0
    } else {
        let max_entropy = (probabilities.len() as f64).ln();
        (entropy / max_entropy).clamp(0.0, 1.0)
    };

    (best_index, best_prob, margin, entropy, normalized_entropy)
}

/// Normalizes candidate raw log-likelihoods at `temperature` into a `CandidateScoreVector`.
fn build_score_vector(
    raw_log_likelihoods: Vec<f64>,
    temperature: f64,
) -> ServeResult<CandidateScoreVector> {
    validate_temperature(temperature)?;
    let inv_t = 1.0 / temperature;
    let mut scaled = Vec::with_capacity(raw_log_likelihoods.len());
    for &lp in &raw_log_likelihoods {
        if lp.is_nan() || lp == f64::INFINITY {
            return Err(ServeError::InvalidConfig {
                reason: "raw log-likelihoods must not contain NaN or +inf",
            });
        }
        scaled.push(if lp.is_finite() {
            lp * inv_t
        } else {
            f64::NEG_INFINITY
        });
    }
    let lse = log_sum_exp_f64(&scaled)?;
    let mut log_probabilities = Vec::with_capacity(scaled.len());
    let mut probabilities = Vec::with_capacity(scaled.len());
    for &s in &scaled {
        if s.is_finite() {
            let lp = s - lse;
            log_probabilities.push(lp);
            probabilities.push(lp.exp());
        } else {
            log_probabilities.push(f64::NEG_INFINITY);
            probabilities.push(0.0);
        }
    }

    let (best_index, confidence, margin, entropy, normalized_entropy) =
        summarize_distribution(&probabilities);

    Ok(CandidateScoreVector {
        probabilities,
        log_probabilities,
        raw_log_likelihoods,
        best_index,
        confidence,
        margin,
        entropy,
        normalized_entropy,
        temperature,
    })
}

// ============================================================================
// 1. Prefix-Free Candidate Suffix Trie (`CandidateSuffixTrie`)
// ============================================================================

/// Arena node in a [`CandidateSuffixTrie`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrieNode {
    /// Incoming token ID from `parent` (`None` exclusively for the root node `0`).
    pub token_id: Option<u32>,
    /// Parent arena index (`None` exclusively for the root node `0`).
    pub parent: Option<usize>,
    /// Depth from root (`0` for root, `1` for first candidate token, ...).
    pub depth: usize,
    /// Outgoing `(token_id, child_node_index)` transitions.
    pub children: Vec<(u32, usize)>,
    /// Terminal candidate index `k` if this leaf terminates candidate `k`.
    pub terminal_candidate: Option<usize>,
}

/// Calibrated candidate scoring result produced by [`CandidateSuffixTrie`].
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateScoreVector {
    /// Temperature-calibrated normalized probabilities over the `K` candidates (sum = 1.0).
    pub probabilities: Vec<f64>,
    /// Temperature-calibrated normalized log-probabilities over the `K` candidates.
    pub log_probabilities: Vec<f64>,
    /// Exact unnormalized sequence log-likelihoods `log P(c_k | ctx)` prior to candidate normalization.
    pub raw_log_likelihoods: Vec<f64>,
    /// Argmax candidate index (earliest index on exact tie).
    pub best_index: usize,
    /// Highest candidate probability `max_k p_k`.
    pub confidence: f64,
    /// Difference between top-1 and top-2 probabilities (`1.0` when `K == 1`).
    pub margin: f64,
    /// Shannon entropy in nats: `-sum_k p_k ln p_k`.
    pub entropy: f64,
    /// Normalized entropy in `[0, 1]`: `entropy / ln(K)` (`0.0` when `K == 1`).
    pub normalized_entropy: f64,
    /// Temperature `T` used to compute normalized probabilities.
    pub temperature: f64,
}

/// Compact arena-allocated prefix-free token trie for parallel candidate decision scoring.
///
/// Supports:
/// - **Zero-extra-step single-token fast path**: when every candidate is length 1,
///   [`Self::score_single_token_logits`] scores all `K` candidates directly from the single
///   context-end logit vector.
/// - **Shared-prefix deduplication**: multi-token candidates sharing prefixes evaluate each
///   internal prefix node and trie edge at most once.
/// - **Explicit EOS disambiguation**: [`Self::from_candidates_with_eos`] appends an EOS
///   sentinel token to strict-prefix candidates so every candidate occupies a mutually
///   exclusive trie leaf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateSuffixTrie {
    nodes: Vec<TrieNode>,
    candidate_leaf_nodes: Vec<usize>,
    effective_candidates: Vec<Vec<u32>>,
    max_depth: usize,
    eos_disambiguation_token: Option<u32>,
}

impl CandidateSuffixTrie {
    /// Builds a strict prefix-free trie from `candidates`.
    ///
    /// Rejects empty candidate lists, empty token sequences, duplicate sequences, and
    /// prefix-overlapping sequences (use [`Self::from_candidates_with_eos`] to resolve
    /// strict prefixes).
    pub fn from_candidates(candidates: &[Vec<u32>]) -> ServeResult<Self> {
        Self::build_strict(candidates, None)
    }

    /// Builds a prefix-free trie from `candidates`, resolving strict prefix overlaps by
    /// appending `eos_token_id` to any candidate that is a strict prefix of another candidate.
    ///
    /// Still rejects empty candidate lists, empty sequences, exact duplicate inputs, or
    /// collisions where `eos_token_id` itself creates an ambiguous prefix overlap.
    pub fn from_candidates_with_eos(
        candidates: &[Vec<u32>],
        eos_token_id: u32,
    ) -> ServeResult<Self> {
        if candidates.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "candidate list must be non-empty",
            });
        }
        for seq in candidates {
            if seq.is_empty() {
                return Err(ServeError::InvalidConfig {
                    reason: "candidate token sequence must be non-empty",
                });
            }
        }

        // Preliminary trie pass to detect duplicates and identify strict-prefix candidates in O(sum |c_k|).
        struct PrelimNode {
            children: Vec<(u32, usize)>,
            terminal: Option<usize>,
        }
        let mut prelim = vec![PrelimNode {
            children: Vec::new(),
            terminal: None,
        }];
        let mut leaf_for_candidate = Vec::with_capacity(candidates.len());

        for (cand_idx, seq) in candidates.iter().enumerate() {
            let mut cur = 0usize;
            for &tok in seq {
                let next = prelim[cur]
                    .children
                    .iter()
                    .find(|&&(t, _)| t == tok)
                    .map(|&(_, child)| child);
                cur = match next {
                    Some(child) => child,
                    None => {
                        let new_idx = prelim.len();
                        prelim.push(PrelimNode {
                            children: Vec::new(),
                            terminal: None,
                        });
                        prelim[cur].children.push((tok, new_idx));
                        new_idx
                    }
                };
            }
            if prelim[cur].terminal.is_some() {
                return Err(ServeError::InvalidConfig {
                    reason: "duplicate candidate token sequence",
                });
            }
            prelim[cur].terminal = Some(cand_idx);
            leaf_for_candidate.push(cur);
        }

        let mut resolved = Vec::with_capacity(candidates.len());
        for (cand_idx, seq) in candidates.iter().enumerate() {
            let mut eff = seq.clone();
            if !prelim[leaf_for_candidate[cand_idx]].children.is_empty() {
                eff.push(eos_token_id);
            }
            resolved.push(eff);
        }

        Self::build_strict(&resolved, Some(eos_token_id)).map_err(|_| ServeError::InvalidConfig {
            reason: "eos disambiguation token collides with an existing candidate sequence",
        })
    }

    fn build_strict(
        candidates: &[Vec<u32>],
        eos_disambiguation_token: Option<u32>,
    ) -> ServeResult<Self> {
        if candidates.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "candidate list must be non-empty",
            });
        }
        for seq in candidates {
            if seq.is_empty() {
                return Err(ServeError::InvalidConfig {
                    reason: "candidate token sequence must be non-empty",
                });
            }
        }

        let mut nodes = vec![TrieNode {
            token_id: None,
            parent: None,
            depth: 0,
            children: Vec::new(),
            terminal_candidate: None,
        }];
        let mut candidate_leaf_nodes = Vec::with_capacity(candidates.len());
        let mut max_depth = 0usize;

        for (cand_idx, seq) in candidates.iter().enumerate() {
            let mut cur = 0usize;
            for (step, &tok) in seq.iter().enumerate() {
                if nodes[cur].terminal_candidate.is_some() {
                    return Err(ServeError::InvalidConfig {
                        reason: "candidates are not prefix-free; use from_candidates_with_eos to disambiguate",
                    });
                }
                let next = nodes[cur]
                    .children
                    .iter()
                    .find(|&&(t, _)| t == tok)
                    .map(|&(_, child)| child);
                cur = match next {
                    Some(child) => child,
                    None => {
                        let new_idx = nodes.len();
                        nodes.push(TrieNode {
                            token_id: Some(tok),
                            parent: Some(cur),
                            depth: step + 1,
                            children: Vec::new(),
                            terminal_candidate: None,
                        });
                        nodes[cur].children.push((tok, new_idx));
                        new_idx
                    }
                };
            }

            if nodes[cur].terminal_candidate.is_some() {
                return Err(ServeError::InvalidConfig {
                    reason: "duplicate candidate token sequence",
                });
            }
            if !nodes[cur].children.is_empty() {
                return Err(ServeError::InvalidConfig {
                    reason: "candidates are not prefix-free; use from_candidates_with_eos to disambiguate",
                });
            }

            nodes[cur].terminal_candidate = Some(cand_idx);
            candidate_leaf_nodes.push(cur);
            if seq.len() > max_depth {
                max_depth = seq.len();
            }
        }

        Ok(Self {
            nodes,
            candidate_leaf_nodes,
            effective_candidates: candidates.to_vec(),
            max_depth,
            eos_disambiguation_token,
        })
    }

    /// Arena slice of all trie nodes (`nodes[0]` is always the root).
    pub fn nodes(&self) -> &[TrieNode] {
        &self.nodes
    }

    /// Number of candidates `K`.
    pub fn num_candidates(&self) -> usize {
        self.candidate_leaf_nodes.len()
    }

    /// Total number of nodes in the arena (including root).
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Maximum candidate token length in the trie.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Optional EOS disambiguation token used when constructing this trie.
    pub fn eos_disambiguation_token(&self) -> Option<u32> {
        self.eos_disambiguation_token
    }

    /// Effective token sequences stored in the trie (after any EOS disambiguation).
    pub fn effective_candidates(&self) -> &[Vec<u32>] {
        &self.effective_candidates
    }

    /// Arena index of the leaf node terminating `candidate_idx`.
    pub fn leaf_node_index(&self, candidate_idx: usize) -> Option<usize> {
        self.candidate_leaf_nodes.get(candidate_idx).copied()
    }

    /// Reconstructs the root-to-node token path for `node_idx` (`[]` for root `0`).
    pub fn node_prefix(&self, node_idx: usize) -> Option<Vec<u32>> {
        if node_idx >= self.nodes.len() {
            return None;
        }
        let mut path = Vec::with_capacity(self.nodes[node_idx].depth);
        let mut cur = node_idx;
        while let Some(tok) = self.nodes[cur].token_id {
            path.push(tok);
            cur = self.nodes[cur].parent?;
        }
        path.reverse();
        Some(path)
    }

    /// Fast-path indicator: returns `true` iff every candidate has length 1
    /// (requiring zero extra decode steps beyond the context-end logit vector).
    pub fn is_single_token_all(&self) -> bool {
        self.max_depth == 1
    }

    /// Returns minimal internal non-root prefix paths (in breadth-first order) that
    /// require forward evaluation beyond the base context.
    ///
    /// For single-token candidate sets this is empty (`[]`); for multi-token candidates
    /// sharing prefixes, each shared prefix appears exactly once.
    pub fn unique_prefix_paths(&self) -> Vec<Vec<u32>> {
        self.internal_prefix_nodes()
            .into_iter()
            .map(|(_, path)| path)
            .collect()
    }

    /// Returns `(node_idx, prefix_tokens)` pairs in breadth-first order for every internal
    /// non-root node that has outgoing children.
    pub fn internal_prefix_nodes(&self) -> Vec<(usize, Vec<u32>)> {
        let mut queue = std::collections::VecDeque::new();
        let mut result = Vec::new();
        queue.push_back(0usize);

        while let Some(node_idx) = queue.pop_front() {
            for &(_, child_idx) in &self.nodes[node_idx].children {
                if !self.nodes[child_idx].children.is_empty() {
                    if let Some(path) = self.node_prefix(child_idx) {
                        result.push((child_idx, path));
                    }
                    queue.push_back(child_idx);
                }
            }
        }
        result
    }

    /// Zero-extra-step scoring fast path when every candidate is a single token.
    ///
    /// Extracts exact full-vocabulary log-likelihoods `log P_vocab(t_k | ctx)` via
    /// numerically stable `f64` log-sum-exp, then applies temperature scaling `1 / T` and
    /// normalizes across the `K` candidates.
    pub fn score_single_token_logits(
        &self,
        logits: &[f32],
        temperature: f64,
    ) -> ServeResult<CandidateScoreVector> {
        if !self.is_single_token_all() {
            return Err(ServeError::InvalidConfig {
                reason: "score_single_token_logits requires all candidates to be single-token",
            });
        }
        validate_temperature(temperature)?;
        let vocab_lse = log_sum_exp_f32_as_f64(logits)?;

        let mut raw_log_likelihoods = Vec::with_capacity(self.candidate_leaf_nodes.len());
        for &leaf_idx in &self.candidate_leaf_nodes {
            let tok = self.nodes[leaf_idx]
                .token_id
                .ok_or(ServeError::InvalidConfig {
                    reason: "malformed trie leaf without token_id",
                })?;
            let logit = *logits
                .get(tok as usize)
                .ok_or(ServeError::InvalidConfig {
                    reason: "candidate token id exceeds logits vocabulary length",
                })? as f64;
            raw_log_likelihoods.push(if logit.is_finite() {
                logit - vocab_lse
            } else {
                f64::NEG_INFINITY
            });
        }

        build_score_vector(raw_log_likelihoods, temperature)
    }

    /// Tree-factorized exact scoring across arbitrary multi-token candidates.
    ///
    /// Queries `node_log_probs(parent_node_idx, next_token_id)` **exactly once per trie edge**
    /// to obtain `log P(next_token_id | ctx, prefix(parent_node_idx))`, accumulates exact
    /// root-to-leaf sums `log P(c_k | ctx) = sum_d log P(tok_d | ctx, prefix_{<d})`, and
    /// normalizes across the `K` candidates at `temperature`.
    pub fn score_trie_log_probs(
        &self,
        node_log_probs: &dyn Fn(usize, u32) -> f64,
        temperature: f64,
    ) -> ServeResult<CandidateScoreVector> {
        validate_temperature(temperature)?;

        // Arena invariant: every parent index is strictly less than its children indices.
        let mut accum_log_prob = vec![0.0_f64; self.nodes.len()];
        for node_idx in 1..self.nodes.len() {
            let node = &self.nodes[node_idx];
            let parent_idx = node.parent.ok_or(ServeError::InvalidConfig {
                reason: "non-root trie node missing parent",
            })?;
            let tok = node.token_id.ok_or(ServeError::InvalidConfig {
                reason: "non-root trie node missing token_id",
            })?;
            let edge_lp = node_log_probs(parent_idx, tok);
            if edge_lp.is_nan() || edge_lp == f64::INFINITY {
                return Err(ServeError::InvalidConfig {
                    reason: "trie edge log-probability must not be NaN or +inf",
                });
            }
            let parent_lp = accum_log_prob[parent_idx];
            accum_log_prob[node_idx] = if parent_lp.is_finite() && edge_lp.is_finite() {
                parent_lp + edge_lp
            } else {
                f64::NEG_INFINITY
            };
        }

        let mut raw_log_likelihoods = Vec::with_capacity(self.candidate_leaf_nodes.len());
        for &leaf_idx in &self.candidate_leaf_nodes {
            raw_log_likelihoods.push(accum_log_prob[leaf_idx]);
        }

        build_score_vector(raw_log_likelihoods, temperature)
    }
}

// ============================================================================
// 2. Typed System-One Decision Primitives (`DecisionPrimitive`, `DecisionOutput`)
// ============================================================================

/// Strongly typed System-1 decision schema mapped to candidate token sequences.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionPrimitive {
    /// Two-way calibrated decision (`candidate 0 = positive`, `candidate 1 = negative`).
    Binary {
        positive_label: String,
        negative_label: String,
        positive_tokens: Vec<u32>,
        negative_tokens: Vec<u32>,
    },
    /// Categorical decision over `K >= 2` discrete options.
    Choice {
        labels: Vec<String>,
        candidate_tokens: Vec<Vec<u32>>,
    },
    /// Ordered numeric rubric/scale over `K >= 2` discrete levels (e.g. `1.0..=5.0`).
    OrdinalScore {
        levels: Vec<f64>,
        labels: Vec<String>,
        candidate_tokens: Vec<Vec<u32>>,
    },
}

impl DecisionPrimitive {
    /// Validates structural invariants of the decision primitive.
    pub fn validate(&self) -> ServeResult<()> {
        match self {
            Self::Binary {
                positive_tokens,
                negative_tokens,
                ..
            } => {
                if positive_tokens.is_empty() || negative_tokens.is_empty() {
                    return Err(ServeError::InvalidConfig {
                        reason: "binary decision tokens must be non-empty",
                    });
                }
                if positive_tokens == negative_tokens {
                    return Err(ServeError::InvalidConfig {
                        reason: "binary positive and negative token sequences must differ",
                    });
                }
                Ok(())
            }
            Self::Choice {
                labels,
                candidate_tokens,
            } => {
                if labels.len() < 2 {
                    return Err(ServeError::InvalidConfig {
                        reason: "choice decision requires at least 2 candidates",
                    });
                }
                if labels.len() != candidate_tokens.len() {
                    return Err(ServeError::InvalidConfig {
                        reason: "choice labels length must match candidate_tokens length",
                    });
                }
                if candidate_tokens.iter().any(|t| t.is_empty()) {
                    return Err(ServeError::InvalidConfig {
                        reason: "choice candidate token sequences must be non-empty",
                    });
                }
                Ok(())
            }
            Self::OrdinalScore {
                levels,
                labels,
                candidate_tokens,
            } => {
                if levels.len() < 2 {
                    return Err(ServeError::InvalidConfig {
                        reason: "ordinal score decision requires at least 2 levels",
                    });
                }
                if levels.len() != labels.len() || levels.len() != candidate_tokens.len() {
                    return Err(ServeError::InvalidConfig {
                        reason: "ordinal levels, labels, and candidate_tokens must have equal length",
                    });
                }
                if levels.iter().any(|v| !v.is_finite()) {
                    return Err(ServeError::InvalidConfig {
                        reason: "ordinal levels must all be finite numbers",
                    });
                }
                if candidate_tokens.iter().any(|t| t.is_empty()) {
                    return Err(ServeError::InvalidConfig {
                        reason: "ordinal candidate token sequences must be non-empty",
                    });
                }
                Ok(())
            }
        }
    }

    /// Number of candidate outcomes `K`.
    pub fn num_candidates(&self) -> usize {
        match self {
            Self::Binary { .. } => 2,
            Self::Choice { labels, .. } => labels.len(),
            Self::OrdinalScore { levels, .. } => levels.len(),
        }
    }

    /// Extracts ordered candidate token sequences matching the decision indices.
    pub fn candidate_token_sequences(&self) -> Vec<Vec<u32>> {
        match self {
            Self::Binary {
                positive_tokens,
                negative_tokens,
                ..
            } => vec![positive_tokens.clone(), negative_tokens.clone()],
            Self::Choice {
                candidate_tokens, ..
            }
            | Self::OrdinalScore {
                candidate_tokens, ..
            } => candidate_tokens.clone(),
        }
    }

    /// Compiles a strict prefix-free [`CandidateSuffixTrie`] for this primitive.
    pub fn build_trie(&self) -> ServeResult<CandidateSuffixTrie> {
        self.validate()?;
        CandidateSuffixTrie::from_candidates(&self.candidate_token_sequences())
    }

    /// Compiles a [`CandidateSuffixTrie`] with EOS disambiguation for strict prefixes.
    pub fn build_trie_with_eos(&self, eos_token_id: u32) -> ServeResult<CandidateSuffixTrie> {
        self.validate()?;
        CandidateSuffixTrie::from_candidates_with_eos(
            &self.candidate_token_sequences(),
            eos_token_id,
        )
    }
}

/// Calibrated output of a [`DecisionPrimitive::Binary`] evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryDecision {
    pub positive_label: String,
    pub negative_label: String,
    pub p_positive: f64,
    pub p_negative: f64,
    pub verdict: bool,
    pub chosen_label: String,
    pub probabilities: Vec<f64>,
    pub confidence: f64,
    pub margin: f64,
    pub entropy: f64,
    pub normalized_entropy: f64,
}

/// Calibrated output of a [`DecisionPrimitive::Choice`] evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceDecision {
    pub labels: Vec<String>,
    pub best_index: usize,
    pub best_label: String,
    pub probabilities: Vec<f64>,
    pub confidence: f64,
    pub margin: f64,
    pub entropy: f64,
    pub normalized_entropy: f64,
}

/// Calibrated output of a [`DecisionPrimitive::OrdinalScore`] evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct OrdinalScoreDecision {
    pub levels: Vec<f64>,
    pub labels: Vec<String>,
    pub level_probabilities: Vec<f64>,
    pub expected_score: f64,
    pub score_variance: f64,
    pub score_std: f64,
    pub best_index: usize,
    pub best_level: f64,
    pub best_label: String,
    pub confidence: f64,
    pub margin: f64,
    pub entropy: f64,
    pub normalized_entropy: f64,
}

/// Strongly typed calibrated decision result.
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionOutput {
    Binary(BinaryDecision),
    Choice(ChoiceDecision),
    OrdinalScore(OrdinalScoreDecision),
}

impl DecisionOutput {
    /// Highest candidate probability `max_k p_k`.
    pub fn confidence(&self) -> f64 {
        match self {
            Self::Binary(d) => d.confidence,
            Self::Choice(d) => d.confidence,
            Self::OrdinalScore(d) => d.confidence,
        }
    }

    /// Top-1 minus top-2 probability margin.
    pub fn margin(&self) -> f64 {
        match self {
            Self::Binary(d) => d.margin,
            Self::Choice(d) => d.margin,
            Self::OrdinalScore(d) => d.margin,
        }
    }

    /// Shannon entropy in nats.
    pub fn entropy(&self) -> f64 {
        match self {
            Self::Binary(d) => d.entropy,
            Self::Choice(d) => d.entropy,
            Self::OrdinalScore(d) => d.entropy,
        }
    }

    /// Entropy normalized by `ln(K)` in `[0, 1]`.
    pub fn normalized_entropy(&self) -> f64 {
        match self {
            Self::Binary(d) => d.normalized_entropy,
            Self::Choice(d) => d.normalized_entropy,
            Self::OrdinalScore(d) => d.normalized_entropy,
        }
    }

    /// Normalized candidate probability slice (sums to `1.0`).
    pub fn probabilities(&self) -> &[f64] {
        match self {
            Self::Binary(d) => &d.probabilities,
            Self::Choice(d) => &d.probabilities,
            Self::OrdinalScore(d) => &d.level_probabilities,
        }
    }

    /// Standard deviation of the ordinal score distribution (`None` for non-ordinal primitives).
    pub fn ordinal_std(&self) -> Option<f64> {
        match self {
            Self::OrdinalScore(d) => Some(d.score_std),
            Self::Binary(_) | Self::Choice(_) => None,
        }
    }
}

/// Evaluates a [`DecisionPrimitive`] from candidate raw log-scores (or log-likelihoods)
/// using temperature scaling `1 / temperature`.
pub fn evaluate_from_candidate_log_scores(
    primitive: &DecisionPrimitive,
    raw_log_scores: &[f64],
    temperature: f64,
) -> ServeResult<DecisionOutput> {
    primitive.validate()?;
    if raw_log_scores.len() != primitive.num_candidates() {
        return Err(ServeError::InvalidConfig {
            reason: "raw_log_scores length does not match decision primitive candidate count",
        });
    }
    let scored = build_score_vector(raw_log_scores.to_vec(), temperature)?;
    build_decision_output(primitive, &scored)
}

fn build_decision_output(
    primitive: &DecisionPrimitive,
    scored: &CandidateScoreVector,
) -> ServeResult<DecisionOutput> {
    if scored.probabilities.len() != primitive.num_candidates() {
        return Err(ServeError::InvalidConfig {
            reason: "scored vector length does not match decision primitive candidate count",
        });
    }

    match primitive {
        DecisionPrimitive::Binary {
            positive_label,
            negative_label,
            ..
        } => {
            let p_positive = scored.probabilities[0];
            let p_negative = scored.probabilities[1];
            let verdict = p_positive >= p_negative;
            let chosen_label = if verdict {
                positive_label.clone()
            } else {
                negative_label.clone()
            };
            Ok(DecisionOutput::Binary(BinaryDecision {
                positive_label: positive_label.clone(),
                negative_label: negative_label.clone(),
                p_positive,
                p_negative,
                verdict,
                chosen_label,
                probabilities: scored.probabilities.clone(),
                confidence: scored.confidence,
                margin: scored.margin,
                entropy: scored.entropy,
                normalized_entropy: scored.normalized_entropy,
            }))
        }
        DecisionPrimitive::Choice { labels, .. } => Ok(DecisionOutput::Choice(ChoiceDecision {
            labels: labels.clone(),
            best_index: scored.best_index,
            best_label: labels[scored.best_index].clone(),
            probabilities: scored.probabilities.clone(),
            confidence: scored.confidence,
            margin: scored.margin,
            entropy: scored.entropy,
            normalized_entropy: scored.normalized_entropy,
        })),
        DecisionPrimitive::OrdinalScore { levels, labels, .. } => {
            let mut expected_score = 0.0_f64;
            for (&lvl, &p) in levels.iter().zip(scored.probabilities.iter()) {
                expected_score += lvl * p;
            }
            let mut score_variance = 0.0_f64;
            for (&lvl, &p) in levels.iter().zip(scored.probabilities.iter()) {
                let diff = lvl - expected_score;
                score_variance += p * diff * diff;
            }
            if score_variance < 0.0 {
                score_variance = 0.0;
            }
            let score_std = score_variance.sqrt();
            Ok(DecisionOutput::OrdinalScore(OrdinalScoreDecision {
                levels: levels.clone(),
                labels: labels.clone(),
                level_probabilities: scored.probabilities.clone(),
                expected_score,
                score_variance,
                score_std,
                best_index: scored.best_index,
                best_level: levels[scored.best_index],
                best_label: labels[scored.best_index].clone(),
                confidence: scored.confidence,
                margin: scored.margin,
                entropy: scored.entropy,
                normalized_entropy: scored.normalized_entropy,
            }))
        }
    }
}

// ============================================================================
// 3. Statistical Calibration Suite (`CalibrationMetrics`, `TemperatureScaler`)
// ============================================================================

/// Multi-class calibration diagnostics computed over a held-out evaluation batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationMetrics {
    pub sample_count: usize,
    pub accuracy: f64,
    pub mean_confidence: f64,
    pub ece: f64,
    pub mce: f64,
    pub brier_score: f64,
    pub nll: f64,
}

/// Computes exact multi-class calibration metrics with equal-width confidence bins
/// `[b / M, (b + 1) / M)` (with the final bin closed at `1.0`).
///
/// - **ECE**: `sum_b (n_b / N) * |acc(b) - conf(b)|`
/// - **MCE**: `max_b |acc(b) - conf(b)|` over non-empty bins
/// - **Multi-class Brier Score**: `(1 / N) * sum_i sum_k (p_{i,k} - 1[k == y_i])^2`
/// - **NLL**: `-(1 / N) * sum_i ln(max(p_{i,y_i}, 1e-15))`
/// - **Accuracy**: `(1 / N) * sum_i 1[argmax_k p_{i,k} == y_i]`
pub fn compute_calibration_metrics(
    probs_batch: &[Vec<f64>],
    targets: &[usize],
    num_bins: usize,
) -> ServeResult<CalibrationMetrics> {
    if probs_batch.is_empty() {
        return Err(ServeError::InvalidConfig {
            reason: "probs_batch must be non-empty",
        });
    }
    if probs_batch.len() != targets.len() {
        return Err(ServeError::InvalidConfig {
            reason: "probs_batch and targets must have equal length",
        });
    }
    if num_bins == 0 {
        return Err(ServeError::InvalidConfig {
            reason: "num_bins must be greater than zero",
        });
    }

    let n = probs_batch.len();
    let mut bin_counts = vec![0usize; num_bins];
    let mut bin_correct = vec![0.0_f64; num_bins];
    let mut bin_conf = vec![0.0_f64; num_bins];

    let mut total_correct = 0usize;
    let mut total_conf = 0.0_f64;
    let mut total_brier = 0.0_f64;
    let mut total_nll = 0.0_f64;

    for (probs, &target) in probs_batch.iter().zip(targets.iter()) {
        if probs.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "probability vector must be non-empty",
            });
        }
        if target >= probs.len() {
            return Err(ServeError::InvalidConfig {
                reason: "target class index out of bounds",
            });
        }

        let mut prob_sum = 0.0_f64;
        let mut pred_idx = 0usize;
        let mut pred_conf = f64::NEG_INFINITY;
        for (k, &p) in probs.iter().enumerate() {
            if !p.is_finite() || p < 0.0 || p > 1.0 + 1e-6 {
                return Err(ServeError::InvalidConfig {
                    reason: "probabilities must be finite and in [0, 1]",
                });
            }
            prob_sum += p;
            if p > pred_conf {
                pred_conf = p;
                pred_idx = k;
            }
        }
        if (prob_sum - 1.0).abs() > 1e-3 {
            return Err(ServeError::InvalidConfig {
                reason: "probability vector must sum to 1.0",
            });
        }

        let conf = pred_conf.clamp(0.0, 1.0);
        let is_correct = pred_idx == target;
        if is_correct {
            total_correct += 1;
        }
        total_conf += conf;

        let bin_idx = ((conf * (num_bins as f64)).floor() as usize).min(num_bins - 1);
        bin_counts[bin_idx] += 1;
        bin_conf[bin_idx] += conf;
        if is_correct {
            bin_correct[bin_idx] += 1.0;
        }

        let mut sample_brier = 0.0_f64;
        for (k, &p) in probs.iter().enumerate() {
            let y = if k == target { 1.0 } else { 0.0 };
            let diff = p - y;
            sample_brier += diff * diff;
        }
        total_brier += sample_brier;

        let p_true = probs[target].max(LOG_PROB_EPS);
        total_nll -= p_true.ln();
    }

    let n_f = n as f64;
    let mut ece = 0.0_f64;
    let mut mce = 0.0_f64;
    for b in 0..num_bins {
        let count = bin_counts[b];
        if count > 0 {
            let count_f = count as f64;
            let acc_b = bin_correct[b] / count_f;
            let conf_b = bin_conf[b] / count_f;
            let gap = (acc_b - conf_b).abs();
            ece += (count_f / n_f) * gap;
            if gap > mce {
                mce = gap;
            }
        }
    }

    Ok(CalibrationMetrics {
        sample_count: n,
        accuracy: (total_correct as f64) / n_f,
        mean_confidence: total_conf / n_f,
        ece,
        mce,
        brier_score: total_brier / n_f,
        nll: total_nll / n_f,
    })
}

/// Post-hoc temperature scaling calibrator `p_k = softmax(z_k / T)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemperatureScaler {
    pub temperature: f64,
}

impl Default for TemperatureScaler {
    fn default() -> Self {
        Self { temperature: 1.0 }
    }
}

impl TemperatureScaler {
    /// Creates a scaler with an explicit validated temperature `T > 0`.
    pub fn new(temperature: f64) -> ServeResult<Self> {
        validate_temperature(temperature)?;
        Ok(Self { temperature })
    }

    /// Evaluates exact batch NLL, first derivative `dL/du`, second derivative `d^2L/du^2`,
    /// and Fisher curvature `beta^2 * mean_var` at log-temperature `u = ln(T)`.
    pub(crate) fn nll_and_derivatives(
        logits_batch: &[Vec<f64>],
        targets: &[usize],
        u: f64,
    ) -> (f64, f64, f64, f64) {
        let beta = (-u).exp();
        let beta_sq = beta * beta;
        let n = logits_batch.len() as f64;

        let mut total_loss = 0.0_f64;
        let mut total_grad = 0.0_f64;
        let mut total_var = 0.0_f64;

        for (logits, &target) in logits_batch.iter().zip(targets.iter()) {
            let mut max_s = f64::NEG_INFINITY;
            for &z in logits {
                let s = beta * z;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0_f64;
            for &z in logits {
                sum_exp += (beta * z - max_s).exp();
            }
            let lse = max_s + sum_exp.ln();
            let z_y = logits[target];
            total_loss += -beta * z_y + lse;

            // Compute E_p[Z] and Var_p(Z) in a numerically stable two-pass loop.
            let mut mean_z = 0.0_f64;
            for &z in logits {
                let p = (beta * z - lse).exp();
                mean_z += p * z;
            }
            let mut var_z = 0.0_f64;
            for &z in logits {
                let p = (beta * z - lse).exp();
                let dz = z - mean_z;
                var_z += p * dz * dz;
            }

            total_grad += beta * (z_y - mean_z);
            total_var += var_z;
        }

        let loss = total_loss / n;
        let grad = total_grad / n;
        let fisher = beta_sq * (total_var / n);
        let hess = fisher - grad;
        (loss, grad, hess, fisher)
    }

    /// Fits the optimal positive scalar temperature `T = exp(u)` minimizing exact batch NLL
    /// via damped Newton-Raphson on `u = ln(T)` with analytical first & second derivatives
    /// and Armijo backtracking line search.
    pub fn fit_from_logits(
        logits_batch: &[Vec<f64>],
        targets: &[usize],
        max_iters: usize,
    ) -> ServeResult<Self> {
        if logits_batch.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "logits_batch must be non-empty",
            });
        }
        if logits_batch.len() != targets.len() {
            return Err(ServeError::InvalidConfig {
                reason: "logits_batch and targets must have equal length",
            });
        }
        if max_iters == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "max_iters must be greater than zero",
            });
        }
        for (logits, &target) in logits_batch.iter().zip(targets.iter()) {
            if logits.len() < 2 {
                return Err(ServeError::InvalidConfig {
                    reason: "each logit vector must have at least 2 classes",
                });
            }
            if target >= logits.len() {
                return Err(ServeError::InvalidConfig {
                    reason: "target class index out of bounds",
                });
            }
            if logits.iter().any(|z| !z.is_finite()) {
                return Err(ServeError::InvalidConfig {
                    reason: "logits must all be finite numbers",
                });
            }
        }

        let mut u = 0.0_f64; // Initial T = exp(0) = 1.0
        const GRAD_TOL: f64 = 1e-10;
        const ARMIJO_C1: f64 = 1e-4;
        const MAX_STEP: f64 = 4.0;

        for _ in 0..max_iters {
            let (loss, grad, hess, fisher) = Self::nll_and_derivatives(logits_batch, targets, u);
            if grad.abs() <= GRAD_TOL {
                break;
            }

            // Positive-definite curvature safeguard: exact Newton Hessian when strictly positive,
            // falling back to exact Fisher information when far from the optimum.
            let curv = if hess > 1e-8 {
                hess
            } else {
                fisher.max(1e-6)
            };
            let step = (-grad / curv).clamp(-MAX_STEP, MAX_STEP);
            let directional_deriv = grad * step;
            if directional_deriv >= 0.0 {
                break;
            }

            // Armijo backtracking line search.
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            while alpha >= 1e-12 {
                let u_cand = (u + alpha * step).clamp(LOG_TEMP_MIN, LOG_TEMP_MAX);
                let (loss_cand, _, _, _) = Self::nll_and_derivatives(logits_batch, targets, u_cand);
                if loss_cand <= loss + ARMIJO_C1 * alpha * directional_deriv
                    || (u_cand != u && loss_cand < loss)
                {
                    let delta = (u_cand - u).abs();
                    u = u_cand;
                    accepted = true;
                    if delta < 1e-13 {
                        return Ok(Self {
                            temperature: u.exp(),
                        });
                    }
                    break;
                }
                alpha *= 0.5;
            }

            if !accepted {
                break;
            }
        }

        Ok(Self {
            temperature: u.exp(),
        })
    }

    /// Applies temperature scaling `softmax(raw_logits / self.temperature)` to a logit slice.
    pub fn apply(&self, raw_logits: &[f64]) -> Vec<f64> {
        if raw_logits.is_empty() {
            return Vec::new();
        }
        let inv_t = if self.temperature.is_finite() && self.temperature > 0.0 {
            1.0 / self.temperature
        } else {
            1.0
        };
        let mut max_s = f64::NEG_INFINITY;
        for &z in raw_logits {
            let s = z * inv_t;
            if s > max_s {
                max_s = s;
            }
        }
        if !max_s.is_finite() {
            return vec![0.0; raw_logits.len()];
        }
        let mut probs = Vec::with_capacity(raw_logits.len());
        let mut sum_exp = 0.0_f64;
        for &z in raw_logits {
            let e = if z.is_finite() {
                (z * inv_t - max_s).exp()
            } else {
                0.0
            };
            probs.push(e);
            sum_exp += e;
        }
        if sum_exp > 0.0 {
            for p in &mut probs {
                *p /= sum_exp;
            }
        }
        probs
    }

    /// Applies temperature scaling to an entire batch of logit vectors.
    pub fn apply_batch(&self, logits_batch: &[Vec<f64>]) -> Vec<Vec<f64>> {
        logits_batch.iter().map(|z| self.apply(z)).collect()
    }
}

// ============================================================================
// 4. Confidence-Bounded System-1 -> System-2 Escalation Gate
// ============================================================================

/// Specific threshold violation triggering escalation from System-1 to System-2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EscalationReason {
    LowConfidence {
        observed: f64,
        threshold: f64,
    },
    NarrowMargin {
        observed: f64,
        threshold: f64,
    },
    HighEntropy {
        observed: f64,
        threshold: f64,
    },
    HighOrdinalDispersion {
        observed_std: f64,
        threshold_std: f64,
    },
}

/// Gate verdict returned by [`EscalationPolicy::evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub enum EscalationDecision {
    FastAccept {
        confidence: f64,
        margin: f64,
        normalized_entropy: f64,
    },
    EscalateSystem2 {
        reasons: Vec<EscalationReason>,
        confidence: f64,
        margin: f64,
        normalized_entropy: f64,
    },
}

impl EscalationDecision {
    pub fn is_fast_accept(&self) -> bool {
        matches!(self, Self::FastAccept { .. })
    }

    pub fn is_escalated(&self) -> bool {
        matches!(self, Self::EscalateSystem2 { .. })
    }

    pub fn reasons(&self) -> &[EscalationReason] {
        match self {
            Self::FastAccept { .. } => &[],
            Self::EscalateSystem2 { reasons, .. } => reasons,
        }
    }
}

/// Confidence-bounded acceptance criteria for System-1 fast path vs System-2 escalation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EscalationPolicy {
    pub min_confidence: f64,
    pub min_margin: f64,
    pub max_normalized_entropy: f64,
    pub max_ordinal_std: Option<f64>,
}

impl Default for EscalationPolicy {
    fn default() -> Self {
        Self {
            min_confidence: 0.70,
            min_margin: 0.15,
            max_normalized_entropy: 0.65,
            max_ordinal_std: None,
        }
    }
}

impl EscalationPolicy {
    /// Validates threshold ranges.
    pub fn validate(&self) -> ServeResult<()> {
        if !self.min_confidence.is_finite() || !(0.0..=1.0).contains(&self.min_confidence) {
            return Err(ServeError::InvalidConfig {
                reason: "min_confidence must be in [0.0, 1.0]",
            });
        }
        if !self.min_margin.is_finite() || !(0.0..=1.0).contains(&self.min_margin) {
            return Err(ServeError::InvalidConfig {
                reason: "min_margin must be in [0.0, 1.0]",
            });
        }
        if !self.max_normalized_entropy.is_finite()
            || !(0.0..=1.0).contains(&self.max_normalized_entropy)
        {
            return Err(ServeError::InvalidConfig {
                reason: "max_normalized_entropy must be in [0.0, 1.0]",
            });
        }
        if let Some(max_std) = self.max_ordinal_std {
            if !max_std.is_finite() || max_std < 0.0 {
                return Err(ServeError::InvalidConfig {
                    reason: "max_ordinal_std must be finite and non-negative",
                });
            }
        }
        Ok(())
    }

    /// Evaluates whether a calibrated [`DecisionOutput`] passes all System-1 fast-accept
    /// bounds or must escalate to System-2 deliberation.
    pub fn evaluate(&self, decision: &DecisionOutput) -> EscalationDecision {
        let confidence = decision.confidence();
        let margin = decision.margin();
        let normalized_entropy = decision.normalized_entropy();

        let mut reasons = Vec::new();
        if confidence < self.min_confidence {
            reasons.push(EscalationReason::LowConfidence {
                observed: confidence,
                threshold: self.min_confidence,
            });
        }
        if margin < self.min_margin {
            reasons.push(EscalationReason::NarrowMargin {
                observed: margin,
                threshold: self.min_margin,
            });
        }
        if normalized_entropy > self.max_normalized_entropy {
            reasons.push(EscalationReason::HighEntropy {
                observed: normalized_entropy,
                threshold: self.max_normalized_entropy,
            });
        }
        if let (Some(threshold_std), Some(observed_std)) =
            (self.max_ordinal_std, decision.ordinal_std())
        {
            if observed_std > threshold_std {
                reasons.push(EscalationReason::HighOrdinalDispersion {
                    observed_std,
                    threshold_std,
                });
            }
        }

        if reasons.is_empty() {
            EscalationDecision::FastAccept {
                confidence,
                margin,
                normalized_entropy,
            }
        } else {
            EscalationDecision::EscalateSystem2 {
                reasons,
                confidence,
                margin,
                normalized_entropy,
            }
        }
    }
}

/// Point-in-time snapshot of [`DecisionGateTelemetry`] counters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionGateTelemetrySnapshot {
    pub total_decisions: u64,
    pub fast_accepted: u64,
    pub escalated: u64,
    pub fast_accept_rate: f64,
}

/// Lock-free atomic telemetry counters tracking System-1 fast-accept vs System-2 escalation rates.
#[derive(Debug, Default)]
pub struct DecisionGateTelemetry {
    total_decisions: AtomicU64,
    fast_accepted: AtomicU64,
    escalated: AtomicU64,
}

impl DecisionGateTelemetry {
    pub const fn new() -> Self {
        Self {
            total_decisions: AtomicU64::new(0),
            fast_accepted: AtomicU64::new(0),
            escalated: AtomicU64::new(0),
        }
    }

    /// Atomically records an [`EscalationDecision`].
    pub fn record(&self, decision: &EscalationDecision) {
        self.total_decisions.fetch_add(1, Ordering::Relaxed);
        match decision {
            EscalationDecision::FastAccept { .. } => {
                self.fast_accepted.fetch_add(1, Ordering::Relaxed);
            }
            EscalationDecision::EscalateSystem2 { .. } => {
                self.escalated.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn total_decisions(&self) -> u64 {
        self.total_decisions.load(Ordering::Relaxed)
    }

    pub fn fast_accepted(&self) -> u64 {
        self.fast_accepted.load(Ordering::Relaxed)
    }

    pub fn escalated(&self) -> u64 {
        self.escalated.load(Ordering::Relaxed)
    }

    /// Fraction of evaluated decisions accepted on the System-1 fast path (`0.0` if empty).
    pub fn fast_accept_rate(&self) -> f64 {
        let total = self.total_decisions();
        if total == 0 {
            0.0
        } else {
            (self.fast_accepted() as f64) / (total as f64)
        }
    }

    /// Fraction of evaluated decisions escalated to System-2 (`0.0` if empty).
    pub fn escalation_rate(&self) -> f64 {
        let total = self.total_decisions();
        if total == 0 {
            0.0
        } else {
            (self.escalated() as f64) / (total as f64)
        }
    }

    pub fn reset(&self) {
        self.total_decisions.store(0, Ordering::Relaxed);
        self.fast_accepted.store(0, Ordering::Relaxed);
        self.escalated.store(0, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> DecisionGateTelemetrySnapshot {
        let total_decisions = self.total_decisions();
        let fast_accepted = self.fast_accepted();
        let escalated = self.escalated();
        let fast_accept_rate = if total_decisions == 0 {
            0.0
        } else {
            (fast_accepted as f64) / (total_decisions as f64)
        };
        DecisionGateTelemetrySnapshot {
            total_decisions,
            fast_accepted,
            escalated,
            fast_accept_rate,
        }
    }
}

// ============================================================================
// 5. Integrated Layer 5 Decision Runtime Facade (`DecisionRuntime`)
// ============================================================================

/// End-to-end decision evaluation artifact emitted by [`DecisionRuntime`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionEvalReport {
    pub output: DecisionOutput,
    pub escalation: EscalationDecision,
    pub temperature: f64,
}

/// Top-level calibrated Layer 5 decision runtime combining temperature calibration,
/// prefix-free trie scoring, escalation gating, and lock-free gate telemetry.
#[derive(Debug, Default)]
pub struct DecisionRuntime {
    scaler: TemperatureScaler,
    policy: EscalationPolicy,
    telemetry: DecisionGateTelemetry,
}

impl DecisionRuntime {
    pub fn new(scaler: TemperatureScaler, policy: EscalationPolicy) -> ServeResult<Self> {
        validate_temperature(scaler.temperature)?;
        policy.validate()?;
        Ok(Self {
            scaler,
            policy,
            telemetry: DecisionGateTelemetry::new(),
        })
    }

    pub fn scaler(&self) -> TemperatureScaler {
        self.scaler
    }

    pub fn set_scaler(&mut self, scaler: TemperatureScaler) -> ServeResult<()> {
        validate_temperature(scaler.temperature)?;
        self.scaler = scaler;
        Ok(())
    }

    pub fn policy(&self) -> EscalationPolicy {
        self.policy
    }

    pub fn set_policy(&mut self, policy: EscalationPolicy) -> ServeResult<()> {
        policy.validate()?;
        self.policy = policy;
        Ok(())
    }

    pub fn telemetry(&self) -> &DecisionGateTelemetry {
        &self.telemetry
    }

    /// Evaluates a single-token decision primitive directly from context-end `f32` logits,
    /// applies the configured temperature scaler and escalation gate, and updates telemetry.
    pub fn evaluate_single_token(
        &self,
        primitive: &DecisionPrimitive,
        trie: &CandidateSuffixTrie,
        logits: &[f32],
    ) -> ServeResult<DecisionEvalReport> {
        primitive.validate()?;
        let scored = trie.score_single_token_logits(logits, self.scaler.temperature)?;
        let output = build_decision_output(primitive, &scored)?;
        let escalation = self.policy.evaluate(&output);
        self.telemetry.record(&escalation);
        Ok(DecisionEvalReport {
            output,
            escalation,
            temperature: self.scaler.temperature,
        })
    }

    /// Evaluates a multi-token decision primitive over a compiled [`CandidateSuffixTrie`],
    /// applies the configured temperature scaler and escalation gate, and updates telemetry.
    pub fn evaluate_trie(
        &self,
        primitive: &DecisionPrimitive,
        trie: &CandidateSuffixTrie,
        node_log_probs: &dyn Fn(usize, u32) -> f64,
    ) -> ServeResult<DecisionEvalReport> {
        primitive.validate()?;
        let scored = trie.score_trie_log_probs(node_log_probs, self.scaler.temperature)?;
        let output = build_decision_output(primitive, &scored)?;
        let escalation = self.policy.evaluate(&output);
        self.telemetry.record(&escalation);
        Ok(DecisionEvalReport {
            output,
            escalation,
            temperature: self.scaler.temperature,
        })
    }

    /// Evaluates a decision primitive directly from precomputed candidate raw log-scores,
    /// applies the configured temperature scaler and escalation gate, and updates telemetry.
    pub fn evaluate_log_scores(
        &self,
        primitive: &DecisionPrimitive,
        raw_log_scores: &[f64],
    ) -> ServeResult<DecisionEvalReport> {
        let output =
            evaluate_from_candidate_log_scores(primitive, raw_log_scores, self.scaler.temperature)?;
        let escalation = self.policy.evaluate(&output);
        self.telemetry.record(&escalation);
        Ok(DecisionEvalReport {
            output,
            escalation,
            temperature: self.scaler.temperature,
        })
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn analytical_derivatives_match_central_finite_differences() {
        let logits = vec![
            vec![2.4, -0.7, 0.5, -1.2],
            vec![-0.3, 1.9, 1.1, 0.2],
            vec![0.8, 0.4, -1.5, 2.2],
            vec![1.5, 1.4, -0.2, -0.9],
        ];
        let targets = vec![0, 2, 3, 1];
        let eps = 1e-6_f64;

        for &u in &[-1.2, -0.4, 0.0, 0.7, 1.5] {
            let (_, grad, hess, _) = TemperatureScaler::nll_and_derivatives(&logits, &targets, u);
            let (l_plus, g_plus, _, _) =
                TemperatureScaler::nll_and_derivatives(&logits, &targets, u + eps);
            let (l_minus, g_minus, _, _) =
                TemperatureScaler::nll_and_derivatives(&logits, &targets, u - eps);

            let fd_grad = (l_plus - l_minus) / (2.0 * eps);
            let fd_hess = (g_plus - g_minus) / (2.0 * eps);

            assert!(
                (grad - fd_grad).abs() < 1e-8,
                "u={u}: grad={grad} vs fd_grad={fd_grad}"
            );
            assert!(
                (hess - fd_hess).abs() < 1e-7,
                "u={u}: hess={hess} vs fd_hess={fd_hess}"
            );
        }
    }
}
