//! Model-Agnostic KV-Cache Compression, Pruning & Head-Routing Policies.
//!
//! Zero external crates, zero model-specific logic:
//! - [`BlockSparseConfig`]: Query-aware Dynamic Block-Sparse PagedAttention (Quest/NSA/DSA)
//!   retaining all KV blocks losslessly while dynamically selecting sink + top-K + local blocks.
//! - [`SnapKvConfig`]: Observation-window prompt KV selection with 1D score pooling.
//! - [`FastKvTspConfig`]: Token-Selective Propagation (TSP) for prefill compute reduction,
//!   decoupled from optional per-layer [`SnapKvConfig`] KV retention budgets.
//! - [`KvPruningPolicy`]: Unified prefill pruning / propagation policy enum.
//! - [`DuoLayerHeadSpec`] & [`DuoHeadProfile`]: Global retrieval-vs-streaming KV head
//!   classification, GQA head permutation mapping, and zero-dependency JSON roundtrip I/O.

use std::fmt::Write as _;

use crate::core::sched::{ServeError, ServeResult};

/// Query-aware Dynamic Block-Sparse PagedAttention configuration (Quest/NSA/DSA).
///
/// Retains all KV blocks losslessly in paged memory while dynamically selecting, at each
/// decode step, `sink_blocks` initial prefix blocks + `top_k_blocks` highest-scoring middle
/// blocks (scored via per-block key bounding boxes) + `local_blocks` trailing local blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSparseConfig {
    /// Number of dynamic query-selected middle KV blocks per decode step (Quest/NSA/DSA).
    pub top_k_blocks: usize,
    /// Number of initial prefix blocks always pinned (attention sinks).
    pub sink_blocks: usize,
    /// Number of trailing local blocks always pinned (must be >= 1 to include current token's block).
    pub local_blocks: usize,
    /// Minimum sequence block count required before sparse selection activates (0 => auto = sink+local+top_k+1).
    pub min_blocks_to_activate: usize,
}

impl Default for BlockSparseConfig {
    fn default() -> Self {
        Self {
            top_k_blocks: 8,
            sink_blocks: 1,
            local_blocks: 2,
            min_blocks_to_activate: 0,
        }
    }
}

impl BlockSparseConfig {
    /// Validates all Dynamic Block-Sparse configuration invariants.
    pub fn validate(&self) -> ServeResult<()> {
        if self.top_k_blocks == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "BlockSparseConfig top_k_blocks must be > 0",
            });
        }
        if self.local_blocks == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "BlockSparseConfig local_blocks must be >= 1",
            });
        }
        Ok(())
    }

    /// Effective minimum sequence block count required before dynamic sparse selection activates.
    #[inline]
    pub fn effective_min_blocks(&self) -> usize {
        self.min_blocks_to_activate.max(
            self.sink_blocks
                .saturating_add(self.local_blocks)
                .saturating_add(self.top_k_blocks)
                .saturating_add(1),
        )
    }
}

/// 1D pooling kernel applied to observation-window attention scores before top-K selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvScorePoolMode {
    #[default]
    Max,
    Avg,
}

/// Prompt-time KV selection policy (SnapKV): scores prompt positions from the trailing
/// `obs_window` queries, applies 1D pooling (`pool_kernel`, `pool_mode`), pins initial
/// `num_sink_tokens`, and retains at most `kv_budget` KV entries per head/layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnapKvConfig {
    pub obs_window: usize,
    pub kv_budget: usize,
    pub num_sink_tokens: usize,
    pub pool_kernel: usize,
    pub pool_mode: KvScorePoolMode,
    pub shared_across_heads: bool,
}

impl Default for SnapKvConfig {
    fn default() -> Self {
        Self {
            obs_window: 32,
            kv_budget: 256,
            num_sink_tokens: 4,
            pool_kernel: 7,
            pool_mode: KvScorePoolMode::Max,
            shared_across_heads: false,
        }
    }
}

impl SnapKvConfig {
    /// Validates all SnapKV configuration invariants.
    pub fn validate(&self) -> ServeResult<()> {
        if self.obs_window == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "SnapKvConfig obs_window must be > 0",
            });
        }
        if self.kv_budget == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "SnapKvConfig kv_budget must be > 0",
            });
        }
        if self.pool_kernel == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "SnapKvConfig pool_kernel must be > 0",
            });
        }
        if self.obs_window.saturating_add(self.num_sink_tokens) > self.kv_budget {
            return Err(ServeError::InvalidConfig {
                reason: "SnapKvConfig kv_budget must be >= obs_window + num_sink_tokens",
            });
        }
        Ok(())
    }

    /// Effective retained KV length for a prompt of length `raw_seq_len`.
    #[inline]
    pub fn effective_kept_len(&self, raw_seq_len: usize) -> usize {
        raw_seq_len.min(self.kv_budget)
    }
}

/// FastKV Token-Selective Propagation (TSP) configuration, optionally paired with an
/// independent [`SnapKvConfig`] for decoupled KV retention budgeting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FastKvTspConfig {
    pub tsp_layer: usize,
    pub tsp_rate: f32,
    pub obs_window: usize,
    pub num_sink_tokens: usize,
    pub pool_kernel: usize,
    pub pool_mode: KvScorePoolMode,
    pub min_seq_len: usize,
    pub snap_kv: Option<SnapKvConfig>,
}

impl Default for FastKvTspConfig {
    fn default() -> Self {
        Self {
            tsp_layer: 15,
            tsp_rate: 0.25,
            obs_window: 32,
            num_sink_tokens: 4,
            pool_kernel: 7,
            pool_mode: KvScorePoolMode::Max,
            min_seq_len: 128,
            snap_kv: None,
        }
    }
}

impl FastKvTspConfig {
    /// Validates FastKV TSP parameters and any attached decoupled [`SnapKvConfig`].
    pub fn validate(&self) -> ServeResult<()> {
        if !self.tsp_rate.is_finite() || self.tsp_rate <= 0.0 || self.tsp_rate > 1.0 {
            return Err(ServeError::InvalidConfig {
                reason: "FastKvTspConfig tsp_rate must be finite and in (0.0, 1.0]",
            });
        }
        if self.obs_window == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "FastKvTspConfig obs_window must be > 0",
            });
        }
        if self.pool_kernel == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "FastKvTspConfig pool_kernel must be > 0",
            });
        }
        if let Some(snap) = &self.snap_kv {
            snap.validate()?;
        }
        Ok(())
    }

    /// Computes the propagated token length after `tsp_layer` for a prompt of length `seq_len`.
    #[inline]
    pub fn target_tsp_len(&self, seq_len: usize) -> usize {
        if seq_len <= self.min_seq_len {
            seq_len
        } else {
            ((seq_len as f32 * self.tsp_rate).ceil() as usize)
                .max(self.obs_window.saturating_add(self.num_sink_tokens))
                .min(seq_len)
        }
    }
}

/// Top-level model-agnostic KV pruning & prefill propagation policy attached to [`super::ComposableKvCache`].
#[derive(Clone, Debug, PartialEq, Default)]
pub enum KvPruningPolicy {
    #[default]
    None,
    SnapKv(SnapKvConfig),
    FastKv(FastKvTspConfig),
}

impl KvPruningPolicy {
    /// Validates the active pruning policy.
    pub fn validate(&self) -> ServeResult<()> {
        match self {
            Self::None => Ok(()),
            Self::SnapKv(cfg) => cfg.validate(),
            Self::FastKv(cfg) => cfg.validate(),
        }
    }

    /// Returns the active [`SnapKvConfig`], whether standalone or decoupled inside `FastKv`.
    #[inline]
    pub fn snap_kv_config(&self) -> Option<SnapKvConfig> {
        match self {
            Self::None => None,
            Self::SnapKv(cfg) => Some(*cfg),
            Self::FastKv(cfg) => cfg.snap_kv,
        }
    }

    /// Returns the active [`FastKvTspConfig`] if `FastKv` mode is configured.
    #[inline]
    pub fn fast_kv_config(&self) -> Option<FastKvTspConfig> {
        match self {
            Self::FastKv(cfg) => Some(*cfg),
            Self::None | Self::SnapKv(_) => None,
        }
    }

    /// Effective retained prefill KV length for a prompt of length `raw_seq_len`.
    ///
    /// - `None`: `raw_seq_len`
    /// - `SnapKv`: `raw_seq_len.min(kv_budget)`
    /// - `FastKv`: `raw_seq_len.min(snap.kv_budget)` when decoupled SnapKV is enabled,
    ///   or `target_tsp_len(raw_seq_len)` for post-TSP layers when only TSP is active.
    #[inline]
    pub fn effective_prefill_kv_len(&self, raw_seq_len: usize) -> usize {
        match self {
            Self::None => raw_seq_len,
            Self::SnapKv(cfg) => cfg.effective_kept_len(raw_seq_len),
            Self::FastKv(cfg) => match cfg.snap_kv {
                Some(snap) => snap.effective_kept_len(raw_seq_len),
                None => cfg.target_tsp_len(raw_seq_len),
            },
        }
    }

    /// Per-layer effective retained prefill KV length, accounting for layers before vs after `tsp_layer`.
    #[inline]
    pub fn effective_layer_prefill_kv_len(&self, layer_idx: usize, raw_seq_len: usize) -> usize {
        match self {
            Self::None => raw_seq_len,
            Self::SnapKv(cfg) => cfg.effective_kept_len(raw_seq_len),
            Self::FastKv(cfg) => {
                let layer_in = if layer_idx > cfg.tsp_layer {
                    cfg.target_tsp_len(raw_seq_len)
                } else {
                    raw_seq_len
                };
                match cfg.snap_kv {
                    Some(snap) => snap.effective_kept_len(layer_in),
                    None => layer_in,
                }
            }
        }
    }
}

/// Per-layer DuoAttention KV-head classification & permutation spec.
///
/// `kv_head_order` is a permutation of `0..num_kv_heads` with the `retrieval_kv_heads`
/// full-KV retrieval heads placed first and the remaining streaming heads placed last.
#[derive(Clone, Debug, PartialEq)]
pub struct DuoLayerHeadSpec {
    pub layer_idx: usize,
    pub num_kv_heads: usize,
    pub retrieval_kv_heads: usize,
    pub kv_head_order: Vec<usize>,
    pub head_scores: Vec<f32>,
}

impl DuoLayerHeadSpec {
    /// Validates permutation integrity and score vector length.
    pub fn validate(&self) -> ServeResult<()> {
        if self.num_kv_heads == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "DuoLayerHeadSpec num_kv_heads must be > 0",
            });
        }
        if self.retrieval_kv_heads > self.num_kv_heads {
            return Err(ServeError::InvalidConfig {
                reason: "DuoLayerHeadSpec retrieval_kv_heads exceeds num_kv_heads",
            });
        }
        if self.kv_head_order.len() != self.num_kv_heads {
            return Err(ServeError::InvalidConfig {
                reason: "DuoLayerHeadSpec kv_head_order length must equal num_kv_heads",
            });
        }
        if self.head_scores.len() != self.num_kv_heads {
            return Err(ServeError::InvalidConfig {
                reason: "DuoLayerHeadSpec head_scores length must equal num_kv_heads",
            });
        }
        if self.head_scores.iter().any(|s| !s.is_finite()) {
            return Err(ServeError::InvalidConfig {
                reason: "DuoLayerHeadSpec head_scores must be finite",
            });
        }
        let mut seen = vec![false; self.num_kv_heads];
        for &h in &self.kv_head_order {
            if h >= self.num_kv_heads || seen[h] {
                return Err(ServeError::InvalidConfig {
                    reason: "DuoLayerHeadSpec kv_head_order must be a valid permutation of 0..num_kv_heads",
                });
            }
            seen[h] = true;
        }
        Ok(())
    }

    /// Number of streaming (sink + sliding-window) KV heads in this layer.
    #[inline]
    pub fn streaming_kv_heads(&self) -> usize {
        self.num_kv_heads - self.retrieval_kv_heads
    }

    /// Expands `kv_head_order` by the GQA group size `g = num_q_heads / num_kv_heads` so that
    /// reordered query heads stay aligned with their corresponding reordered KV heads.
    pub fn q_head_order(&self, num_q_heads: usize) -> ServeResult<Vec<usize>> {
        if self.num_kv_heads == 0 || num_q_heads == 0 || num_q_heads % self.num_kv_heads != 0 {
            return Err(ServeError::InvalidConfig {
                reason: "DuoLayerHeadSpec::q_head_order requires num_q_heads > 0 divisible by num_kv_heads",
            });
        }
        if self.kv_head_order.len() != self.num_kv_heads {
            return Err(ServeError::InvalidConfig {
                reason: "DuoLayerHeadSpec kv_head_order length must equal num_kv_heads",
            });
        }
        let g = num_q_heads / self.num_kv_heads;
        let mut out = Vec::with_capacity(num_q_heads);
        for &kv_h in &self.kv_head_order {
            if kv_h >= self.num_kv_heads {
                return Err(ServeError::InvalidConfig {
                    reason: "DuoLayerHeadSpec kv_head_order contains out-of-range head index",
                });
            }
            let base = kv_h * g;
            for offset in 0..g {
                out.push(base + offset);
            }
        }
        Ok(out)
    }

    /// Inverse of [`Self::q_head_order`] for restoring original query-head order after split attention.
    pub fn inverse_q_head_order(&self, num_q_heads: usize) -> ServeResult<Vec<usize>> {
        let forward = self.q_head_order(num_q_heads)?;
        let mut inv = vec![0usize; num_q_heads];
        for (new_idx, &orig_idx) in forward.iter().enumerate() {
            inv[orig_idx] = new_idx;
        }
        Ok(inv)
    }
}

/// Whole-model DuoAttention head-routing profile partitioning KV heads globally into
/// full-context Retrieval heads and constant-memory Streaming (sink + window) heads.
#[derive(Clone, Debug, PartialEq)]
pub struct DuoHeadProfile {
    pub sink_tokens: usize,
    pub window_size: usize,
    pub retrieval_ratio: f32,
    pub layers: Vec<DuoLayerHeadSpec>,
}

impl DuoHeadProfile {
    /// Constructs a [`DuoHeadProfile`] by globally ranking all `(layer, kv_head)` scores across
    /// the model so the top `retrieval_ratio` fraction of KV heads are marked Retrieval, placing
    /// retrieval heads first in each layer's `kv_head_order` while preserving relative order
    /// within the retrieval and streaming subsets.
    pub fn from_scores(
        layer_scores: &[Vec<f32>],
        retrieval_ratio: f32,
        sink_tokens: usize,
        window_size: usize,
    ) -> ServeResult<Self> {
        if layer_scores.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "DuoHeadProfile::from_scores requires at least one layer",
            });
        }
        if !retrieval_ratio.is_finite() || !(0.0..=1.0).contains(&retrieval_ratio) {
            return Err(ServeError::InvalidConfig {
                reason: "DuoHeadProfile retrieval_ratio must be finite and in [0.0, 1.0]",
            });
        }
        if window_size == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "DuoHeadProfile window_size must be > 0",
            });
        }

        let mut ranked: Vec<(f32, usize, usize)> = Vec::new();
        for (li, scores) in layer_scores.iter().enumerate() {
            if scores.is_empty() {
                return Err(ServeError::InvalidConfig {
                    reason: "DuoHeadProfile::from_scores layer must have at least one KV head",
                });
            }
            for (hi, &s) in scores.iter().enumerate() {
                if !s.is_finite() {
                    return Err(ServeError::InvalidConfig {
                        reason: "DuoHeadProfile::from_scores scores must be finite",
                    });
                }
                ranked.push((s, li, hi));
            }
        }

        let total_heads = ranked.len();
        let target_retrieval = ((total_heads as f32) * retrieval_ratio)
            .round()
            .clamp(0.0, total_heads as f32) as usize;

        ranked.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut is_retrieval: Vec<Vec<bool>> = layer_scores
            .iter()
            .map(|scores| vec![false; scores.len()])
            .collect();
        for &(_, li, hi) in ranked.iter().take(target_retrieval) {
            is_retrieval[li][hi] = true;
        }

        let mut layers = Vec::with_capacity(layer_scores.len());
        for (li, scores) in layer_scores.iter().enumerate() {
            let num_kv_heads = scores.len();
            let mut retrieval = Vec::new();
            let mut streaming = Vec::new();
            for (hi, &is_ret) in is_retrieval[li].iter().take(num_kv_heads).enumerate() {
                if is_ret {
                    retrieval.push(hi);
                } else {
                    streaming.push(hi);
                }
            }
            let retrieval_kv_heads = retrieval.len();
            let mut kv_head_order = Vec::with_capacity(num_kv_heads);
            kv_head_order.extend_from_slice(&retrieval);
            kv_head_order.extend_from_slice(&streaming);
            layers.push(DuoLayerHeadSpec {
                layer_idx: li,
                num_kv_heads,
                retrieval_kv_heads,
                kv_head_order,
                head_scores: scores.clone(),
            });
        }

        let profile = Self {
            sink_tokens,
            window_size,
            retrieval_ratio,
            layers,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Validates profile-level and per-layer invariants.
    pub fn validate(&self) -> ServeResult<()> {
        if self.window_size == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "DuoHeadProfile window_size must be > 0",
            });
        }
        if !self.retrieval_ratio.is_finite() || !(0.0..=1.0).contains(&self.retrieval_ratio) {
            return Err(ServeError::InvalidConfig {
                reason: "DuoHeadProfile retrieval_ratio must be finite and in [0.0, 1.0]",
            });
        }
        for layer in &self.layers {
            layer.validate()?;
        }
        Ok(())
    }

    /// Total number of retrieval KV heads summed across all layers.
    pub fn total_retrieval_heads(&self) -> usize {
        self.layers.iter().map(|l| l.retrieval_kv_heads).sum()
    }

    /// Total number of KV heads summed across all layers.
    pub fn total_kv_heads(&self) -> usize {
        self.layers.iter().map(|l| l.num_kv_heads).sum()
    }

    /// Serializes this profile into clean, deterministic JSON without external crates.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.layers.len() * 160);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"sink_tokens\": {},", self.sink_tokens);
        let _ = writeln!(out, "  \"window_size\": {},", self.window_size);
        out.push_str("  \"retrieval_ratio\": ");
        write_json_f32(&mut out, self.retrieval_ratio);
        out.push_str(",\n  \"layers\": [");
        if !self.layers.is_empty() {
            out.push('\n');
        }
        for (i, layer) in self.layers.iter().enumerate() {
            out.push_str("    {\n");
            let _ = writeln!(out, "      \"layer_idx\": {},", layer.layer_idx);
            let _ = writeln!(out, "      \"num_kv_heads\": {},", layer.num_kv_heads);
            let _ = writeln!(
                out,
                "      \"retrieval_kv_heads\": {},",
                layer.retrieval_kv_heads
            );
            out.push_str("      \"kv_head_order\": [");
            for (j, &h) in layer.kv_head_order.iter().enumerate() {
                if j > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{h}");
            }
            out.push_str("],\n      \"head_scores\": [");
            for (j, &score) in layer.head_scores.iter().enumerate() {
                if j > 0 {
                    out.push_str(", ");
                }
                write_json_f32(&mut out, score);
            }
            out.push_str("]\n    }");
            if i + 1 < self.layers.len() {
                out.push(',');
            }
            out.push('\n');
        }
        if !self.layers.is_empty() {
            out.push_str("  ");
        }
        out.push_str("]\n}");
        out
    }

    /// Deserializes a [`DuoHeadProfile`] from JSON without external crates.
    pub fn from_json(s: &str) -> ServeResult<Self> {
        let mut parser = JsonCursor::new(s);
        let profile = parser.parse_duo_head_profile()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(ServeError::InvalidConfig {
                reason: "unexpected trailing tokens in DuoHeadProfile JSON",
            });
        }
        profile.validate()?;
        Ok(profile)
    }
}

fn write_json_f32(out: &mut String, v: f32) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("0.0");
    }
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser for `DuoHeadProfile`
// ============================================================================

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> ServeResult<()> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(ServeError::InvalidConfig {
                reason: "malformed JSON syntax in DuoHeadProfile",
            }),
        }
    }

    fn parse_string(&mut self) -> ServeResult<String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.peek().ok_or(ServeError::InvalidConfig {
                        reason: "unterminated JSON string escape",
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err(ServeError::InvalidConfig {
                                    reason: "incomplete \\uXXXX escape in JSON string",
                                });
                            }
                            let hex = core::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| ServeError::InvalidConfig {
                                    reason: "invalid UTF-8 in \\uXXXX escape",
                                })?;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| {
                                ServeError::InvalidConfig {
                                    reason: "invalid hex digit in \\uXXXX escape",
                                }
                            })?;
                            self.pos += 4;
                            let ch = char::from_u32(code).ok_or(ServeError::InvalidConfig {
                                reason: "invalid Unicode scalar in \\uXXXX escape",
                            })?;
                            out.push(ch);
                        }
                        _ => {
                            return Err(ServeError::InvalidConfig {
                                reason: "unsupported JSON string escape sequence",
                            })
                        }
                    }
                }
                _ if b < 0x20 => {
                    return Err(ServeError::InvalidConfig {
                        reason: "unescaped control character in JSON string",
                    });
                }
                _ => {
                    // Preserve full UTF-8 sequences cleanly.
                    let start = self.pos - 1;
                    let ch_len = if b < 0x80 {
                        1
                    } else if b & 0xE0 == 0xC0 {
                        2
                    } else if b & 0xF0 == 0xE0 {
                        3
                    } else if b & 0xF8 == 0xF0 {
                        4
                    } else {
                        return Err(ServeError::InvalidConfig {
                            reason: "invalid UTF-8 byte in JSON string",
                        });
                    };
                    if start + ch_len > self.bytes.len() {
                        return Err(ServeError::InvalidConfig {
                            reason: "truncated UTF-8 character in JSON string",
                        });
                    }
                    let slice = core::str::from_utf8(&self.bytes[start..start + ch_len]).map_err(
                        |_| ServeError::InvalidConfig {
                            reason: "invalid UTF-8 in JSON string",
                        },
                    )?;
                    out.push_str(slice);
                    self.pos = start + ch_len;
                }
            }
        }
        Err(ServeError::InvalidConfig {
            reason: "unterminated JSON string",
        })
    }

    fn take_number_slice(&mut self) -> ServeResult<&'a str> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == digits_start {
            return Err(ServeError::InvalidConfig {
                reason: "expected JSON number in DuoHeadProfile",
            });
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == frac_start {
                return Err(ServeError::InvalidConfig {
                    reason: "malformed fractional JSON number in DuoHeadProfile",
                });
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == exp_start {
                return Err(ServeError::InvalidConfig {
                    reason: "malformed exponent in JSON number",
                });
            }
        }
        core::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| ServeError::InvalidConfig {
            reason: "invalid UTF-8 in JSON number",
        })
    }

    fn parse_usize(&mut self) -> ServeResult<usize> {
        let tok = self.take_number_slice()?;
        tok.parse::<usize>().map_err(|_| ServeError::InvalidConfig {
            reason: "expected non-negative integer in DuoHeadProfile JSON",
        })
    }

    fn parse_f32(&mut self) -> ServeResult<f32> {
        let tok = self.take_number_slice()?;
        let val = tok.parse::<f32>().map_err(|_| ServeError::InvalidConfig {
            reason: "expected finite float in DuoHeadProfile JSON",
        })?;
        if !val.is_finite() {
            return Err(ServeError::InvalidConfig {
                reason: "non-finite float in DuoHeadProfile JSON",
            });
        }
        Ok(val)
    }

    fn parse_usize_array(&mut self) -> ServeResult<Vec<usize>> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_usize()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(ServeError::InvalidConfig {
                        reason: "expected ',' or ']' in integer array",
                    })
                }
            }
        }
    }

    fn parse_f32_array(&mut self) -> ServeResult<Vec<f32>> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_f32()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(ServeError::InvalidConfig {
                        reason: "expected ',' or ']' in float array",
                    })
                }
            }
        }
    }

    fn skip_value(&mut self) -> ServeResult<()> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(ServeError::InvalidConfig {
                                reason: "malformed nested JSON object",
                            })
                        }
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(ServeError::InvalidConfig {
                                reason: "malformed nested JSON array",
                            })
                        }
                    }
                }
            }
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(())
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.take_number_slice()?;
                Ok(())
            }
            _ => Err(ServeError::InvalidConfig {
                reason: "unexpected JSON value token",
            }),
        }
    }

    fn parse_layer_spec(&mut self) -> ServeResult<DuoLayerHeadSpec> {
        self.expect_byte(b'{')?;
        let mut layer_idx: Option<usize> = None;
        let mut num_kv_heads: Option<usize> = None;
        let mut retrieval_kv_heads: Option<usize> = None;
        let mut kv_head_order: Option<Vec<usize>> = None;
        let mut head_scores: Option<Vec<f32>> = None;

        self.skip_ws();
        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;
                match key.as_str() {
                    "layer_idx" => layer_idx = Some(self.parse_usize()?),
                    "num_kv_heads" => num_kv_heads = Some(self.parse_usize()?),
                    "retrieval_kv_heads" => retrieval_kv_heads = Some(self.parse_usize()?),
                    "kv_head_order" => kv_head_order = Some(self.parse_usize_array()?),
                    "head_scores" => head_scores = Some(self.parse_f32_array()?),
                    _ => self.skip_value()?,
                }
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => break,
                    _ => {
                        return Err(ServeError::InvalidConfig {
                            reason: "expected ',' or '}' in DuoLayerHeadSpec JSON",
                        })
                    }
                }
            }
        }
        self.expect_byte(b'}')?;

        Ok(DuoLayerHeadSpec {
            layer_idx: layer_idx.ok_or(ServeError::InvalidConfig {
                reason: "missing 'layer_idx' in DuoLayerHeadSpec JSON",
            })?,
            num_kv_heads: num_kv_heads.ok_or(ServeError::InvalidConfig {
                reason: "missing 'num_kv_heads' in DuoLayerHeadSpec JSON",
            })?,
            retrieval_kv_heads: retrieval_kv_heads.ok_or(ServeError::InvalidConfig {
                reason: "missing 'retrieval_kv_heads' in DuoLayerHeadSpec JSON",
            })?,
            kv_head_order: kv_head_order.ok_or(ServeError::InvalidConfig {
                reason: "missing 'kv_head_order' in DuoLayerHeadSpec JSON",
            })?,
            head_scores: head_scores.ok_or(ServeError::InvalidConfig {
                reason: "missing 'head_scores' in DuoLayerHeadSpec JSON",
            })?,
        })
    }

    fn parse_layers_array(&mut self) -> ServeResult<Vec<DuoLayerHeadSpec>> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_layer_spec()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => {
                    return Err(ServeError::InvalidConfig {
                        reason: "expected ',' or ']' in DuoHeadProfile layers array",
                    })
                }
            }
        }
    }

    fn parse_duo_head_profile(&mut self) -> ServeResult<DuoHeadProfile> {
        self.expect_byte(b'{')?;
        let mut sink_tokens: Option<usize> = None;
        let mut window_size: Option<usize> = None;
        let mut retrieval_ratio: Option<f32> = None;
        let mut layers: Option<Vec<DuoLayerHeadSpec>> = None;

        self.skip_ws();
        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;
                match key.as_str() {
                    "sink_tokens" => sink_tokens = Some(self.parse_usize()?),
                    "window_size" => window_size = Some(self.parse_usize()?),
                    "retrieval_ratio" => retrieval_ratio = Some(self.parse_f32()?),
                    "layers" => layers = Some(self.parse_layers_array()?),
                    _ => self.skip_value()?,
                }
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => break,
                    _ => {
                        return Err(ServeError::InvalidConfig {
                            reason: "expected ',' or '}' in DuoHeadProfile JSON",
                        })
                    }
                }
            }
        }
        self.expect_byte(b'}')?;

        Ok(DuoHeadProfile {
            sink_tokens: sink_tokens.ok_or(ServeError::InvalidConfig {
                reason: "missing 'sink_tokens' in DuoHeadProfile JSON",
            })?,
            window_size: window_size.ok_or(ServeError::InvalidConfig {
                reason: "missing 'window_size' in DuoHeadProfile JSON",
            })?,
            retrieval_ratio: retrieval_ratio.ok_or(ServeError::InvalidConfig {
                reason: "missing 'retrieval_ratio' in DuoHeadProfile JSON",
            })?,
            layers: layers.ok_or(ServeError::InvalidConfig {
                reason: "missing 'layers' in DuoHeadProfile JSON",
            })?,
        })
    }
}
