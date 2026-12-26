#![forbid(unsafe_code)]
//! Phase 2 Multimodal, Looped Diffusion, Intern DvD, Physical AI Dual-System, and
//! Unified Streaming ASR Serving Primitives (`exec::multimodal_runtime`).
//!
//! Pure inference runtime (ZERO training loops, ZERO Layer 6 `synop-framework` imports — INV-5,
//! ZERO external crates, ZERO `.unwrap()`/`.expect()` in production paths):
//! - [`FramePackContextCompressor`] & [`RollingVideoKvCache`]: Self-Forcing / CausVid / FramePack /
//!   Diffusion Forcing $O(1)$-token rolling video KV context with pinned sink frames, 1x recent
//!   window, hierarchical average-pooled middle tiers, per-frame noise levels $t_f$, and exact
//!   world-model branch rollback (`rewind_to_frame`).
//! - [`DiffusionStepCacheRuntime`]: Unified TeaCache (polynomial timestep-embedding drift
//!   accumulation) and TaylorSeer (exact Newton backward divided-difference feature forecasting up
//!   to order 3) DiT step-skipping cache.
//! - [`DecoupledVisionPrefillPipeline`]: InternVL3.5 DvD asynchronous vision-encode / LLM-prefill
//!   decoupling with `modality_hash` zero-redundant-ViT deduplication and head-of-line-free
//!   token-budget batch packing.
//! - [`AsyncDualSystemCoordinator`]: Physical AI dual-system (low-Hz System 2 VLM/VLN plan +
//!   high-Hz System 1 Flow/Diffusion policy) coordinator with Real-Time Chunking (RTC) exact
//!   prefix preservation, exponential soft-mask transition stitching, action magnitude/jerk safety
//!   clamping, stale-plan watchdog damping, and immediate e-stop.
//! - [`AsrStreamSession`] & [`UnifiedAsrStreamController`]: Parakeet-TDT / Moonshine v2 / Uni-ASR /
//!   FireRedASR2S / Moshi full-duplex streaming ASR controller with single-checkpoint live
//!   Offline <-> Streaming switching, ergodic bounded sliding-window memory, spectral RMS VAD
//!   endpointing, TDT duration-skip cursor advancement, and atomic CoW barge-in rollback.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

use crate::core::sched::{ServeError, ServeResult};

// ============================================================================
// 1. RollingVideoKvCache & FramePackContextCompressor
//    (Self-Forcing / CausVid / FramePack / Diffusion Forcing)
// ============================================================================

/// Configuration for FramePack hierarchical video KV context compression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FramePackConfig {
    /// Number of initial anchor frames pinned permanently at 1x resolution.
    pub num_sink_frames: usize,
    /// Number of latest non-sink frames retained at 1x resolution.
    pub recent_window_frames: usize,
    /// Hierarchical pooling strides applied to progressively older middle frames (e.g. `[2, 4, 8]`).
    pub compression_strides: Vec<usize>,
    /// Hard upper bound on total active context tokens across sink + compressed middle + recent.
    pub max_total_context_tokens: usize,
    /// Token count of a single uncompressed (1x) video frame.
    pub tokens_per_frame: usize,
}

impl FramePackConfig {
    /// Validates all structural invariants so the $O(1)$ token budget is always satisfiable.
    pub fn validate(&self) -> ServeResult<()> {
        if self.tokens_per_frame == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "FramePackConfig.tokens_per_frame must be > 0",
            });
        }
        if self.max_total_context_tokens == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "FramePackConfig.max_total_context_tokens must be > 0",
            });
        }
        for &stride in &self.compression_strides {
            if stride < 2 {
                return Err(ServeError::InvalidConfig {
                    reason: "FramePackConfig.compression_strides entries must be >= 2",
                });
            }
        }
        let mandatory_frames = self
            .num_sink_frames
            .checked_add(self.recent_window_frames)
            .ok_or(ServeError::InvalidConfig {
                reason: "FramePackConfig frame count overflow",
            })?
            .max(1);
        let mandatory_tokens = mandatory_frames
            .checked_mul(self.tokens_per_frame)
            .ok_or(ServeError::InvalidConfig {
                reason: "FramePackConfig mandatory token budget overflow",
            })?;
        if self.max_total_context_tokens < mandatory_tokens {
            return Err(ServeError::InvalidConfig {
                reason: "max_total_context_tokens must fit sink + recent 1x frames",
            });
        }
        Ok(())
    }

    /// Computes token count of one frame at `compression_level` (`0` = 1x, `1..=L` = `strides[level-1]`).
    #[inline]
    pub fn tokens_at_level(&self, compression_level: usize) -> usize {
        if compression_level == 0 {
            return self.tokens_per_frame;
        }
        match self.compression_strides.get(compression_level - 1) {
            Some(&stride) if stride > 1 => self.tokens_per_frame.div_ceil(stride).max(1),
            _ => self.tokens_per_frame,
        }
    }
}

/// Active KV cache slot for a single video frame with Diffusion Forcing per-frame noise level.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoFrameSlot {
    pub frame_idx: usize,
    /// Diffusion Forcing independent per-frame noise level $t_f \ge 0$.
    pub noise_level_t: f32,
    /// `0` for 1x uncompressed (sink / recent), `1..=compression_strides.len()` for pooled tiers.
    pub compression_level: usize,
    /// Number of active KV tokens occupied by this frame in the attention context.
    pub token_count: usize,
    /// Frame KV summary / latent features (average-pooled when `compression_level > 0`).
    pub features: Vec<f32>,
}

/// Summary telemetry for [`RollingVideoKvCache`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollingVideoContextStats {
    pub total_frames_seen: usize,
    pub active_frames_stored: usize,
    pub active_context_tokens: usize,
    pub compression_ratio: f64,
    pub mean_active_noise_t: f32,
}

/// Deterministic hierarchical FramePack average-pooling compressor.
#[derive(Debug, Clone)]
pub struct FramePackContextCompressor {
    config: FramePackConfig,
}

impl FramePackContextCompressor {
    /// Creates a validated [`FramePackContextCompressor`].
    pub fn new(config: FramePackConfig) -> ServeResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the compressor configuration.
    #[inline]
    pub fn config(&self) -> &FramePackConfig {
        &self.config
    }

    /// Deterministically average-pools one uncompressed frame to `compression_level`.
    ///
    /// When `raw.features.len()` is a multiple of `tokens_per_frame`, pooling averages adjacent
    /// token feature rows of shape `[tokens_per_frame, feat_dim]` with stride `s`. Otherwise,
    /// contiguous feature chunks of length `s` are average-pooled directly.
    pub fn compress_frame(
        &self,
        raw: &VideoFrameSlot,
        compression_level: usize,
    ) -> ServeResult<VideoFrameSlot> {
        if compression_level == 0 {
            return Ok(VideoFrameSlot {
                frame_idx: raw.frame_idx,
                noise_level_t: raw.noise_level_t,
                compression_level: 0,
                token_count: self.config.tokens_per_frame,
                features: raw.features.clone(),
            });
        }
        let stride = *self
            .config
            .compression_strides
            .get(compression_level - 1)
            .ok_or(ServeError::InvalidConfig {
                reason: "compression_level exceeds configured compression_strides",
            })?;
        let (out_tokens, pooled) =
            Self::average_pool_features(&raw.features, self.config.tokens_per_frame, stride);
        Ok(VideoFrameSlot {
            frame_idx: raw.frame_idx,
            noise_level_t: raw.noise_level_t,
            compression_level,
            token_count: out_tokens,
            features: pooled,
        })
    }

    /// Packs chronological `middle_frames` (oldest -> newest) into at most `middle_budget` tokens,
    /// applying finer pooling strides to newer frames and coarser strides to older frames.
    pub fn pack_middle_frames(
        &self,
        middle_frames: &[VideoFrameSlot],
        middle_budget: usize,
    ) -> ServeResult<Vec<VideoFrameSlot>> {
        if middle_frames.is_empty() || middle_budget == 0 {
            return Ok(Vec::new());
        }

        let num_levels = self.config.compression_strides.len();
        if num_levels == 0 {
            let max_frames = middle_budget / self.config.tokens_per_frame;
            let start = middle_frames.len().saturating_sub(max_frames);
            return Ok(middle_frames[start..].to_vec());
        }

        let mut selected_rev: Vec<VideoFrameSlot> = Vec::new();
        let mut remaining_budget = middle_budget;
        let mut cursor_from_end = middle_frames.len();

        for tier_idx in 0..num_levels {
            if cursor_from_end == 0 || remaining_budget == 0 {
                break;
            }
            let level = tier_idx + 1;
            let tok_per_frame = self.config.tokens_at_level(level);
            if remaining_budget < tok_per_frame {
                continue;
            }

            let remaining_tiers = num_levels - tier_idx;
            let max_fit_all = remaining_budget / tok_per_frame;
            let take_count = if cursor_from_end <= max_fit_all || remaining_tiers == 1 {
                cursor_from_end.min(max_fit_all)
            } else {
                let tier_budget = remaining_budget / remaining_tiers;
                let tier_quota = (tier_budget / tok_per_frame).max(1);
                cursor_from_end.min(tier_quota).min(max_fit_all)
            };

            let start_idx = cursor_from_end - take_count;
            for raw_slot in middle_frames[start_idx..cursor_from_end].iter().rev() {
                let compressed = self.compress_frame(raw_slot, level)?;
                remaining_budget = remaining_budget.saturating_sub(compressed.token_count);
                selected_rev.push(compressed);
            }
            cursor_from_end = start_idx;
        }

        selected_rev.reverse();
        Ok(selected_rev)
    }

    fn average_pool_features(
        features: &[f32],
        raw_tokens: usize,
        stride: usize,
    ) -> (usize, Vec<f32>) {
        if stride <= 1 {
            return (raw_tokens, features.to_vec());
        }
        let out_tokens = raw_tokens.div_ceil(stride).max(1);
        if features.is_empty() {
            return (out_tokens, Vec::new());
        }

        if raw_tokens > 0 && features.len() % raw_tokens == 0 {
            let feat_dim = features.len() / raw_tokens;
            let mut pooled = Vec::with_capacity(out_tokens * feat_dim);
            for chunk_idx in 0..out_tokens {
                let t_start = chunk_idx * stride;
                let t_end = (t_start + stride).min(raw_tokens);
                let count = (t_end - t_start) as f64;
                for d in 0..feat_dim {
                    let mut acc = 0.0_f64;
                    for t in t_start..t_end {
                        acc += features[t * feat_dim + d] as f64;
                    }
                    pooled.push((acc / count) as f32);
                }
            }
            (out_tokens, pooled)
        } else {
            let out_len = features.len().div_ceil(stride).max(1);
            let mut pooled = Vec::with_capacity(out_len);
            for chunk in features.chunks(stride) {
                let acc: f64 = chunk.iter().map(|&v| v as f64).sum();
                pooled.push((acc / chunk.len() as f64) as f32);
            }
            (out_tokens, pooled)
        }
    }
}

/// Rolling $O(1)$-budget Video KV Cache with sink pinning, 1x recent window,
/// FramePack hierarchical compression, Diffusion Forcing noise tracking, and exact rewind.
#[derive(Debug, Clone)]
pub struct RollingVideoKvCache {
    compressor: FramePackContextCompressor,
    sink_history: Vec<VideoFrameSlot>,
    non_sink_history: Vec<VideoFrameSlot>,
    active_slots: Vec<VideoFrameSlot>,
    last_frame_idx: Option<usize>,
}

impl RollingVideoKvCache {
    /// Creates an empty [`RollingVideoKvCache`] enforcing `config.max_total_context_tokens`.
    pub fn new(config: FramePackConfig) -> ServeResult<Self> {
        let compressor = FramePackContextCompressor::new(config)?;
        Ok(Self {
            compressor,
            sink_history: Vec::new(),
            non_sink_history: Vec::new(),
            active_slots: Vec::new(),
            last_frame_idx: None,
        })
    }

    /// Returns the underlying [`FramePackConfig`].
    #[inline]
    pub fn config(&self) -> &FramePackConfig {
        self.compressor.config()
    }

    /// Returns the active chronological KV slots currently resident in the bounded context.
    #[inline]
    pub fn active_slots(&self) -> &[VideoFrameSlot] {
        &self.active_slots
    }

    /// Pushes a new video frame with its per-frame Diffusion Forcing noise level `noise_level_t`
    /// and latent features, automatically maintaining pinned sink frames, 1x recent frames, and
    /// strictly bounded `active_context_tokens <= max_total_context_tokens`.
    pub fn push_frame(
        &mut self,
        frame_idx: usize,
        noise_level_t: f32,
        features: Vec<f32>,
    ) -> ServeResult<()> {
        if !noise_level_t.is_finite() || noise_level_t < 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "VideoFrameSlot.noise_level_t must be finite and >= 0.0",
            });
        }
        if features.is_empty() || !features.iter().all(|v| v.is_finite()) {
            return Err(ServeError::InvalidConfig {
                reason: "VideoFrameSlot.features must be non-empty and finite",
            });
        }
        if let Some(prev_idx) = self.last_frame_idx {
            if frame_idx <= prev_idx {
                return Err(ServeError::InvalidConfig {
                    reason: "frame_idx must strictly increase unless rewound via rewind_to_frame",
                });
            }
        }

        let slot = VideoFrameSlot {
            frame_idx,
            noise_level_t,
            compression_level: 0,
            token_count: self.compressor.config().tokens_per_frame,
            features,
        };

        if self.sink_history.len() < self.compressor.config().num_sink_frames {
            self.sink_history.push(slot);
        } else {
            self.non_sink_history.push(slot);
        }
        self.last_frame_idx = Some(frame_idx);
        self.rebuild_active_slots()
    }

    /// Updates an existing frame's Diffusion Forcing noise level and features in place
    /// (e.g., as a noisy frame denoises from `t = 0.8 -> 0.0`) and refreshes the active context.
    pub fn update_frame_noise(
        &mut self,
        frame_idx: usize,
        noise_level_t: f32,
        features: Vec<f32>,
    ) -> ServeResult<()> {
        if !noise_level_t.is_finite() || noise_level_t < 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "noise_level_t must be finite and >= 0.0",
            });
        }
        if features.is_empty() || !features.iter().all(|v| v.is_finite()) {
            return Err(ServeError::InvalidConfig {
                reason: "features must be non-empty and finite",
            });
        }
        let target = self
            .sink_history
            .iter_mut()
            .find(|s| s.frame_idx == frame_idx)
            .or_else(|| {
                self.non_sink_history
                    .iter_mut()
                    .find(|s| s.frame_idx == frame_idx)
            })
            .ok_or(ServeError::InvalidConfig {
                reason: "frame_idx not found in RollingVideoKvCache",
            })?;
        target.noise_level_t = noise_level_t;
        target.features = features;
        self.rebuild_active_slots()
    }

    /// Atomically rewinds the rolling video KV context back to `frame_idx` for interactive
    /// world-model branching/rollback, restoring exact sink/middle/recent state at `frame_idx`.
    pub fn rewind_to_frame(&mut self, frame_idx: usize) -> ServeResult<()> {
        let exists = self.sink_history.iter().any(|s| s.frame_idx == frame_idx)
            || self
                .non_sink_history
                .iter()
                .any(|s| s.frame_idx == frame_idx);
        if !exists {
            return Err(ServeError::InvalidConfig {
                reason: "rewind_to_frame target frame_idx not present in history",
            });
        }

        self.sink_history.retain(|s| s.frame_idx <= frame_idx);
        self.non_sink_history.retain(|s| s.frame_idx <= frame_idx);
        self.last_frame_idx = Some(frame_idx);
        self.rebuild_active_slots()
    }

    /// Returns aggregate telemetry for the active bounded video context.
    pub fn context_summary(&self) -> RollingVideoContextStats {
        let total_frames_seen = self.sink_history.len() + self.non_sink_history.len();
        let active_frames_stored = self.active_slots.len();
        let active_context_tokens: usize = self.active_slots.iter().map(|s| s.token_count).sum();
        let uncompressed_tokens = total_frames_seen * self.compressor.config().tokens_per_frame;
        let compression_ratio = if active_context_tokens == 0 {
            1.0
        } else {
            uncompressed_tokens as f64 / active_context_tokens as f64
        };
        let mean_active_noise_t = if active_frames_stored == 0 {
            0.0
        } else {
            let sum: f64 = self
                .active_slots
                .iter()
                .map(|s| s.noise_level_t as f64)
                .sum();
            (sum / active_frames_stored as f64) as f32
        };

        RollingVideoContextStats {
            total_frames_seen,
            active_frames_stored,
            active_context_tokens,
            compression_ratio,
            mean_active_noise_t,
        }
    }

    fn rebuild_active_slots(&mut self) -> ServeResult<()> {
        let cfg = self.compressor.config();
        let recent_keep = cfg.recent_window_frames.min(self.non_sink_history.len());
        let recent_split = self.non_sink_history.len() - recent_keep;

        let sink_tokens = self.sink_history.len() * cfg.tokens_per_frame;
        let recent_tokens = recent_keep * cfg.tokens_per_frame;
        let middle_budget = cfg
            .max_total_context_tokens
            .saturating_sub(sink_tokens + recent_tokens);

        // Bound the slice inspected by the coarsest possible token size so each push is O(1)
        // in `max_total_context_tokens` even after 10,000+ frames.
        let min_tok_per_middle = if cfg.compression_strides.is_empty() {
            cfg.tokens_per_frame
        } else {
            cfg.compression_strides
                .iter()
                .map(|&s| cfg.tokens_per_frame.div_ceil(s).max(1))
                .min()
                .unwrap_or(cfg.tokens_per_frame)
        };
        let max_candidate_middle = middle_budget / min_tok_per_middle.max(1);
        let middle_start = recent_split.saturating_sub(max_candidate_middle);
        let middle_candidates = &self.non_sink_history[middle_start..recent_split];
        let packed_middle = self
            .compressor
            .pack_middle_frames(middle_candidates, middle_budget)?;

        let mut active = Vec::with_capacity(
            self.sink_history.len() + packed_middle.len() + recent_keep,
        );
        active.extend(self.sink_history.iter().cloned());
        active.extend(packed_middle);
        active.extend(self.non_sink_history[recent_split..].iter().cloned());
        self.active_slots = active;
        Ok(())
    }
}

// ============================================================================
// 2. DiffusionStepCacheRuntime (TeaCache + TaylorSeer Unified Cache)
// ============================================================================

/// Step-skipping and feature-forecasting policy for DiT / Flow Matching diffusion inference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DiffusionCachePolicy {
    /// Timestep-Embedding-Aware Cache (TeaCache): rescales `timestep_embed_delta_l1` using cubic
    /// polynomial `c[0] + c[1]*x + c[2]*x^2 + c[3]*x^3`, accumulates relative drift across skipped
    /// steps, and reuses the last exact cached feature tensor while `acc_drift < l1_drift_threshold`.
    TeaCache {
        l1_drift_threshold: f32,
        rescale_poly: [f32; 4],
    },
    /// TaylorSeer Feature Forecasting Cache: stores up to `order + 1` recent exact feature
    /// snapshots (`order` in `1..=3`), computes exact Newton backward divided differences, and
    /// extrapolates $\hat{F}(t + \Delta)$ on skipped steps.
    TaylorSeer {
        order: usize,
        compute_interval: usize,
        max_extrapolation_steps: usize,
    },
}

impl DiffusionCachePolicy {
    /// Validates policy bounds.
    pub fn validate(&self) -> ServeResult<()> {
        match *self {
            Self::TeaCache {
                l1_drift_threshold,
                rescale_poly,
            } => {
                if !l1_drift_threshold.is_finite() || l1_drift_threshold < 0.0 {
                    return Err(ServeError::InvalidConfig {
                        reason: "TeaCache l1_drift_threshold must be finite and >= 0.0",
                    });
                }
                if !rescale_poly.iter().all(|c| c.is_finite()) {
                    return Err(ServeError::InvalidConfig {
                        reason: "TeaCache rescale_poly coefficients must be finite",
                    });
                }
            }
            Self::TaylorSeer {
                order,
                compute_interval,
                max_extrapolation_steps: _,
            } => {
                if !(1..=3).contains(&order) {
                    return Err(ServeError::InvalidConfig {
                        reason: "TaylorSeer order must be in 1..=3",
                    });
                }
                if compute_interval == 0 {
                    return Err(ServeError::InvalidConfig {
                        reason: "TaylorSeer compute_interval must be >= 1",
                    });
                }
            }
        }
        Ok(())
    }
}

/// Telemetry reported by [`DiffusionStepCacheRuntime`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffusionCacheTelemetry {
    pub total_steps: usize,
    pub computed_steps: usize,
    pub skipped_steps: usize,
    pub speedup_factor: f64,
}

#[derive(Debug, Clone)]
struct FeatureSnapshot {
    step_idx: usize,
    features: Vec<f32>,
}

/// Unified DiT step-skipping runtime supporting both TeaCache residual reuse and
/// TaylorSeer order 1–3 exact polynomial feature forecasting.
#[derive(Debug, Clone)]
pub struct DiffusionStepCacheRuntime {
    policy: DiffusionCachePolicy,
    snapshots: VecDeque<FeatureSnapshot>,
    feature_dim: Option<usize>,
    accumulated_drift: f64,
    total_steps: usize,
    computed_steps: usize,
    skipped_steps: usize,
}

impl DiffusionStepCacheRuntime {
    /// Creates a new [`DiffusionStepCacheRuntime`] for the given policy.
    pub fn new(policy: DiffusionCachePolicy) -> ServeResult<Self> {
        policy.validate()?;
        Ok(Self {
            policy,
            snapshots: VecDeque::new(),
            feature_dim: None,
            accumulated_drift: 0.0,
            total_steps: 0,
            computed_steps: 0,
            skipped_steps: 0,
        })
    }

    /// Returns the active [`DiffusionCachePolicy`].
    #[inline]
    pub fn policy(&self) -> DiffusionCachePolicy {
        self.policy
    }

    /// Resets cached snapshots, drift accumulator, and step telemetry for a new generation.
    pub fn reset(&mut self) {
        self.snapshots.clear();
        self.feature_dim = None;
        self.accumulated_drift = 0.0;
        self.total_steps = 0;
        self.computed_steps = 0;
        self.skipped_steps = 0;
    }

    /// Decides whether the DiT forward pass must execute at `step_idx` (`true`) or can be
    /// skipped and served via [`Self::predict_or_get_features`] (`false`).
    pub fn should_compute_step(&mut self, step_idx: usize, timestep_embed_delta_l1: f32) -> bool {
        self.total_steps += 1;

        let must_compute = match self.policy {
            DiffusionCachePolicy::TeaCache {
                l1_drift_threshold,
                rescale_poly,
            } => {
                if self.snapshots.is_empty() || !timestep_embed_delta_l1.is_finite() {
                    self.accumulated_drift = 0.0;
                    true
                } else {
                    let x = timestep_embed_delta_l1.abs() as f64;
                    let c0 = rescale_poly[0] as f64;
                    let c1 = rescale_poly[1] as f64;
                    let c2 = rescale_poly[2] as f64;
                    let c3 = rescale_poly[3] as f64;
                    let rescaled = (c0 + x * (c1 + x * (c2 + x * c3))).abs();
                    let candidate = self.accumulated_drift + rescaled;
                    if candidate >= l1_drift_threshold as f64 {
                        self.accumulated_drift = 0.0;
                        true
                    } else {
                        self.accumulated_drift = candidate;
                        false
                    }
                }
            }
            DiffusionCachePolicy::TaylorSeer {
                order,
                compute_interval,
                max_extrapolation_steps,
            } => {
                // Warm up until `order + 1` exact snapshots exist so full order-k derivatives are
                // available for every skipped step.
                if self.snapshots.len() <= order {
                    true
                } else if let Some(last) = self.snapshots.back() {
                    if step_idx <= last.step_idx {
                        true
                    } else {
                        let delta = step_idx - last.step_idx;
                        delta >= compute_interval || delta > max_extrapolation_steps
                    }
                } else {
                    true
                }
            }
        };

        if must_compute {
            self.computed_steps += 1;
        } else {
            self.skipped_steps += 1;
        }
        must_compute
    }

    /// Records the exact feature tensor computed at `step_idx`.
    pub fn record_computed_features(
        &mut self,
        step_idx: usize,
        features: &[f32],
    ) -> ServeResult<()> {
        if features.is_empty() || !features.iter().all(|v| v.is_finite()) {
            return Err(ServeError::InvalidConfig {
                reason: "DiffusionStepCacheRuntime features must be non-empty and finite",
            });
        }
        if let Some(expected_dim) = self.feature_dim {
            if features.len() != expected_dim {
                return Err(ServeError::InvalidConfig {
                    reason: "recorded feature dimension mismatch across diffusion steps",
                });
            }
        } else {
            self.feature_dim = Some(features.len());
        }

        if let Some(last) = self.snapshots.back_mut() {
            if step_idx == last.step_idx {
                last.features.clear();
                last.features.extend_from_slice(features);
                self.accumulated_drift = 0.0;
                return Ok(());
            }
            if step_idx < last.step_idx {
                return Err(ServeError::InvalidConfig {
                    reason: "step_idx must be monotonically non-decreasing",
                });
            }
        }

        let max_snapshots = match self.policy {
            DiffusionCachePolicy::TeaCache { .. } => 1,
            DiffusionCachePolicy::TaylorSeer { order, .. } => order + 1,
        };
        while self.snapshots.len() >= max_snapshots {
            self.snapshots.pop_front();
        }
        self.snapshots.push_back(FeatureSnapshot {
            step_idx,
            features: features.to_vec(),
        });
        self.accumulated_drift = 0.0;
        Ok(())
    }

    /// Returns the exact cached feature tensor if `step_idx` was recorded, reuses the cached
    /// residual under TeaCache, or evaluates the exact Newton backward divided-difference Taylor
    /// extrapolation polynomial at `step_idx` under TaylorSeer.
    pub fn predict_or_get_features(&self, step_idx: usize) -> ServeResult<Vec<f32>> {
        let last = self.snapshots.back().ok_or(ServeError::InvalidConfig {
            reason: "no computed diffusion features recorded yet",
        })?;

        if let Some(exact) = self.snapshots.iter().find(|s| s.step_idx == step_idx) {
            return Ok(exact.features.clone());
        }

        match self.policy {
            DiffusionCachePolicy::TeaCache { .. } => Ok(last.features.clone()),
            DiffusionCachePolicy::TaylorSeer {
                order,
                max_extrapolation_steps,
                ..
            } => {
                if step_idx > last.step_idx
                    && (step_idx - last.step_idx) > max_extrapolation_steps
                {
                    return Err(ServeError::InvalidConfig {
                        reason: "TaylorSeer extrapolation distance exceeds max_extrapolation_steps",
                    });
                }

                // Number of snapshots used: n = min(order + 1, snapshots.len()) in 1..=4.
                let n = self.snapshots.len().min(order + 1);
                let start = self.snapshots.len() - n;
                let dim = last.features.len();
                let target_t = step_idx as f64;

                // Reverse-ordered nodes t_rev[0] = t_K (newest), ..., t_rev[n-1] = t_{K-n+1}.
                let mut nodes_t = [0.0_f64; 4];
                for j in 0..n {
                    let snap = &self.snapshots[start + (n - 1 - j)];
                    nodes_t[j] = snap.step_idx as f64;
                }

                // Precompute Newton basis products: basis[0] = 1, basis[m] = prod_{j=0..m}(t - t_rev[j]).
                let mut basis = [1.0_f64; 4];
                for m in 1..n {
                    basis[m] = basis[m - 1] * (target_t - nodes_t[m - 1]);
                }

                let mut out = Vec::with_capacity(dim);
                let mut dd = [0.0_f64; 4];
                for d in 0..dim {
                    for j in 0..n {
                        let snap = &self.snapshots[start + (n - 1 - j)];
                        dd[j] = snap.features[d] as f64;
                    }
                    // In-place Newton divided-difference table: after pass m, dd[m] holds
                    // F[t_K, t_{K-1}, ..., t_{K-m}], which reproduces the exact Taylor polynomial
                    // of degree n-1 through all n snapshots (uniform or non-uniform spacing).
                    for m in 1..n {
                        for j in (m..n).rev() {
                            let denom = nodes_t[j - m] - nodes_t[j];
                            dd[j] = (dd[j - 1] - dd[j]) / denom;
                        }
                    }
                    let mut predicted = 0.0_f64;
                    for m in 0..n {
                        predicted += dd[m] * basis[m];
                    }
                    out.push(predicted as f32);
                }
                Ok(out)
            }
        }
    }

    /// Returns cumulative step-skipping and speedup telemetry.
    pub fn telemetry(&self) -> DiffusionCacheTelemetry {
        let speedup_factor = if self.computed_steps == 0 {
            1.0
        } else {
            self.total_steps as f64 / self.computed_steps as f64
        };
        DiffusionCacheTelemetry {
            total_steps: self.total_steps,
            computed_steps: self.computed_steps,
            skipped_steps: self.skipped_steps,
            speedup_factor,
        }
    }
}

// ============================================================================
// 3. DecoupledVisionPrefillPipeline (InternVL3.5 DvD)
// ============================================================================

/// Completed Vision Encoder output ticket passed asynchronously from Vision GPUs to LLM Prefill.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionEncodeTicket {
    pub req_id: u64,
    pub modality_hash: u64,
    pub raw_patch_count: usize,
    pub routed_token_count: usize,
    pub resolution_compression_ratio: f32,
    pub embeddings: Vec<f32>,
}

impl VisionEncodeTicket {
    /// Constructs a [`VisionEncodeTicket`] computing `resolution_compression_ratio` from patch counts.
    pub fn new(
        req_id: u64,
        modality_hash: u64,
        raw_patch_count: usize,
        routed_token_count: usize,
        embeddings: Vec<f32>,
    ) -> ServeResult<Self> {
        if raw_patch_count == 0 || routed_token_count == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "raw_patch_count and routed_token_count must be > 0",
            });
        }
        if embeddings.is_empty() || !embeddings.iter().all(|v| v.is_finite()) {
            return Err(ServeError::InvalidConfig {
                reason: "VisionEncodeTicket.embeddings must be non-empty and finite",
            });
        }
        let ratio = raw_patch_count as f32 / routed_token_count as f32;
        Ok(Self {
            req_id,
            modality_hash,
            raw_patch_count,
            routed_token_count,
            resolution_compression_ratio: ratio,
            embeddings,
        })
    }
}

/// Telemetry for [`DecoupledVisionPrefillPipeline`] (InternVL3.5 DvD).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DvDTelemetry {
    pub vision_cache_hits: usize,
    pub unique_vision_encodes: usize,
    pub total_raw_patches: usize,
    pub total_routed_tokens: usize,
    pub vision_token_reduction_ratio: f64,
    pub pending_prefill_tickets: usize,
}

#[derive(Debug, Clone)]
struct CachedVisionEmbedding {
    raw_patch_count: usize,
    routed_token_count: usize,
    resolution_compression_ratio: f32,
    embeddings: Arc<Vec<f32>>,
}

/// Decoupled Vision-Language Deployment (DvD) asynchronous queue between Vision GPUs and LLM
/// Prefill GPUs with `modality_hash` deduplication and head-of-line-free token-budget packing.
#[derive(Debug, Clone)]
pub struct DecoupledVisionPrefillPipeline {
    max_cache_entries: usize,
    vision_cache: HashMap<u64, CachedVisionEmbedding>,
    cache_order: VecDeque<u64>,
    ready_queue: VecDeque<VisionEncodeTicket>,
    vision_cache_hits: usize,
    unique_vision_encodes: usize,
    total_raw_patches: usize,
    total_routed_tokens: usize,
}

impl Default for DecoupledVisionPrefillPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl DecoupledVisionPrefillPipeline {
    /// Default vision-embedding deduplication cache capacity.
    pub const DEFAULT_CACHE_CAPACITY: usize = 1024;

    /// Creates a pipeline with [`Self::DEFAULT_CACHE_CAPACITY`].
    pub fn new() -> Self {
        Self {
            max_cache_entries: Self::DEFAULT_CACHE_CAPACITY,
            vision_cache: HashMap::new(),
            cache_order: VecDeque::new(),
            ready_queue: VecDeque::new(),
            vision_cache_hits: 0,
            unique_vision_encodes: 0,
            total_raw_patches: 0,
            total_routed_tokens: 0,
        }
    }

    /// Creates a pipeline with an explicit vision-embedding cache entry cap.
    pub fn with_cache_capacity(max_cache_entries: usize) -> ServeResult<Self> {
        if max_cache_entries == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "DecoupledVisionPrefillPipeline max_cache_entries must be > 0",
            });
        }
        Ok(Self {
            max_cache_entries,
            ..Self::new()
        })
    }

    /// Checks whether `modality_hash` is already cached (0 ViT encode required).
    #[inline]
    pub fn contains_cached_modality(&self, modality_hash: u64) -> bool {
        self.vision_cache.contains_key(&modality_hash)
    }

    /// Fast-path submission when `modality_hash` is already resident in the vision cache:
    /// enqueues a [`VisionEncodeTicket`] for `req_id` with zero ViT computation and returns
    /// `Ok(true)`. Returns `Ok(false)` on cache miss so the caller dispatches Vision GPU encoding.
    pub fn submit_cached_for_request(
        &mut self,
        req_id: u64,
        modality_hash: u64,
    ) -> ServeResult<bool> {
        let Some(cached) = self.vision_cache.get(&modality_hash).cloned() else {
            return Ok(false);
        };
        self.vision_cache_hits += 1;
        self.total_raw_patches += cached.raw_patch_count;
        self.total_routed_tokens += cached.routed_token_count;
        self.ready_queue.push_back(VisionEncodeTicket {
            req_id,
            modality_hash,
            raw_patch_count: cached.raw_patch_count,
            routed_token_count: cached.routed_token_count,
            resolution_compression_ratio: cached.resolution_compression_ratio,
            embeddings: (*cached.embeddings).clone(),
        });
        Ok(true)
    }

    /// Submits a completed vision encoding ticket to the asynchronous LLM prefill queue.
    ///
    /// Returns `Ok(true)` if `ticket.modality_hash` hit the deduplication cache (reusing canonical
    /// cached embeddings without re-storing), or `Ok(false)` if it was a fresh unique ViT encode.
    pub fn submit_vision_encoded(&mut self, ticket: VisionEncodeTicket) -> ServeResult<bool> {
        if ticket.raw_patch_count == 0 || ticket.routed_token_count == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "VisionEncodeTicket patch/token counts must be > 0",
            });
        }
        if !ticket.resolution_compression_ratio.is_finite()
            || ticket.resolution_compression_ratio <= 0.0
        {
            return Err(ServeError::InvalidConfig {
                reason: "VisionEncodeTicket.resolution_compression_ratio must be finite and > 0",
            });
        }
        if ticket.embeddings.is_empty() || !ticket.embeddings.iter().all(|v| v.is_finite()) {
            return Err(ServeError::InvalidConfig {
                reason: "VisionEncodeTicket.embeddings must be non-empty and finite",
            });
        }

        if let Some(cached) = self.vision_cache.get(&ticket.modality_hash).cloned() {
            self.vision_cache_hits += 1;
            self.total_raw_patches += cached.raw_patch_count;
            self.total_routed_tokens += cached.routed_token_count;
            self.ready_queue.push_back(VisionEncodeTicket {
                req_id: ticket.req_id,
                modality_hash: ticket.modality_hash,
                raw_patch_count: cached.raw_patch_count,
                routed_token_count: cached.routed_token_count,
                resolution_compression_ratio: cached.resolution_compression_ratio,
                embeddings: (*cached.embeddings).clone(),
            });
            return Ok(true);
        }

        if self.vision_cache.len() >= self.max_cache_entries {
            if let Some(evict_hash) = self.cache_order.pop_front() {
                self.vision_cache.remove(&evict_hash);
            }
        }
        let cached = CachedVisionEmbedding {
            raw_patch_count: ticket.raw_patch_count,
            routed_token_count: ticket.routed_token_count,
            resolution_compression_ratio: ticket.resolution_compression_ratio,
            embeddings: Arc::new(ticket.embeddings.clone()),
        };
        self.vision_cache.insert(ticket.modality_hash, cached);
        self.cache_order.push_back(ticket.modality_hash);

        self.unique_vision_encodes += 1;
        self.total_raw_patches += ticket.raw_patch_count;
        self.total_routed_tokens += ticket.routed_token_count;
        self.ready_queue.push_back(ticket);
        Ok(false)
    }

    /// Packs ready tickets into a single LLM prefill batch whose total `routed_token_count` is
    /// strictly `<= max_tokens_budget`, skipping oversized head tickets to avoid head-of-line
    /// blocking while maintaining FIFO order among fitting requests.
    pub fn pop_ready_for_prefill(&mut self, max_tokens_budget: usize) -> Vec<VisionEncodeTicket> {
        if max_tokens_budget == 0 || self.ready_queue.is_empty() {
            return Vec::new();
        }
        let mut selected = Vec::new();
        let mut remaining_budget = max_tokens_budget;
        let mut deferred = VecDeque::with_capacity(self.ready_queue.len());

        while let Some(ticket) = self.ready_queue.pop_front() {
            if ticket.routed_token_count <= remaining_budget {
                remaining_budget -= ticket.routed_token_count;
                selected.push(ticket);
            } else {
                deferred.push_back(ticket);
            }
        }
        self.ready_queue = deferred;
        selected
    }

    /// Returns the number of encoded vision tickets currently queued for LLM prefill.
    #[inline]
    pub fn pending_count(&self) -> usize {
        self.ready_queue.len()
    }

    /// Returns aggregate DvD cache and visual token reduction telemetry.
    pub fn telemetry(&self) -> DvDTelemetry {
        let vision_token_reduction_ratio = if self.total_routed_tokens == 0 {
            1.0
        } else {
            self.total_raw_patches as f64 / self.total_routed_tokens as f64
        };
        DvDTelemetry {
            vision_cache_hits: self.vision_cache_hits,
            unique_vision_encodes: self.unique_vision_encodes,
            total_raw_patches: self.total_raw_patches,
            total_routed_tokens: self.total_routed_tokens,
            vision_token_reduction_ratio,
            pending_prefill_tickets: self.ready_queue.len(),
        }
    }
}

// ============================================================================
// 4. AsyncDualSystemCoordinator
//    (GR00T N1 / Helix / SmolVLA / InternVLA-N1 DualVLN / pi_0.5 + RTC)
// ============================================================================

/// Hard real-time safety envelope enforced on every emitted Physical AI action vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionSafetySpec {
    pub action_dim: usize,
    pub max_abs_action: f32,
    pub max_delta_per_tick: f32,
    pub emergency_stop: bool,
}

impl ActionSafetySpec {
    /// Validates action dimensions and safety limits.
    pub fn validate(&self) -> ServeResult<()> {
        if self.action_dim == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "ActionSafetySpec.action_dim must be > 0",
            });
        }
        if !self.max_abs_action.is_finite() || self.max_abs_action <= 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "ActionSafetySpec.max_abs_action must be finite and > 0",
            });
        }
        if !self.max_delta_per_tick.is_finite() || self.max_delta_per_tick <= 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "ActionSafetySpec.max_delta_per_tick must be finite and > 0",
            });
        }
        Ok(())
    }
}

/// Real-Time Chunking (RTC) asynchronous prefix stitching configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtcChunkConfig {
    pub chunk_horizon: usize,
    pub committed_prefix_len: usize,
    pub inference_delay_steps: usize,
    pub soft_mask_decay: f32,
}

impl RtcChunkConfig {
    /// Validates horizon, committed prefix, and exponential soft-mask decay parameters.
    pub fn validate(&self) -> ServeResult<()> {
        if self.chunk_horizon == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "RtcChunkConfig.chunk_horizon must be > 0",
            });
        }
        if self.committed_prefix_len > self.chunk_horizon {
            return Err(ServeError::InvalidConfig {
                reason: "RtcChunkConfig.committed_prefix_len cannot exceed chunk_horizon",
            });
        }
        if !self.soft_mask_decay.is_finite() || self.soft_mask_decay <= 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "RtcChunkConfig.soft_mask_decay must be finite and > 0",
            });
        }
        Ok(())
    }
}

/// Low-frequency (e.g., 7–9 Hz) System 2 VLM/VLN semantic latent plan.
#[derive(Debug, Clone, PartialEq)]
pub struct System2LatentPlan {
    pub epoch: u64,
    pub issued_at_ms: f64,
    pub latent_goal: Vec<f32>,
    pub subtask_tag: String,
}

/// Safe control action output emitted at each high-frequency System 1 tick (e.g., 50–200 Hz).
#[derive(Debug, Clone, PartialEq)]
pub struct DualSystemTickOutput {
    pub action: Vec<f32>,
    pub active_plan_epoch: u64,
    pub plan_age_ms: f64,
    pub stale_plan_fallback: bool,
    pub emergency_stopped: bool,
    pub clamped_by_safety: bool,
    pub chunk_step_idx: usize,
    pub tick_jitter_ms: f64,
}

/// Jitter, safety, and Real-Time Chunking stitching telemetry for [`AsyncDualSystemCoordinator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualSystemTelemetry {
    pub total_ticks: u64,
    pub system2_plans_published: u64,
    pub system1_chunks_stitched: u64,
    pub rtc_prefix_steps_preserved: u64,
    pub rtc_transition_steps_blended: u64,
    pub stale_plan_ticks: u64,
    pub safety_clamp_events: u64,
    pub emergency_stop_ticks: u64,
    pub max_tick_jitter_ms: f64,
    pub mean_tick_jitter_ms: f64,
}

/// Asynchronous System 2 (low-Hz VLM/VLN) + System 1 (high-Hz Flow/Diffusion) control coordinator
/// implementing Real-Time Chunking (RTC) prefix preservation, exponential soft-mask blending,
/// velocity/jerk clamping, stale-plan watchdog damping, and immediate emergency-stop.
#[derive(Debug, Clone)]
pub struct AsyncDualSystemCoordinator {
    safety: ActionSafetySpec,
    rtc_config: RtcChunkConfig,
    nominal_tick_ms: f64,
    max_stale_ms: f64,
    stale_damping_factor: f32,
    latest_plan: Option<System2LatentPlan>,
    active_chunk: Vec<Vec<f32>>,
    active_chunk_clamped: Vec<bool>,
    active_chunk_plan_epoch: u64,
    chunk_cursor: usize,
    last_emitted_action: Vec<f32>,
    last_tick_ms: Option<f64>,
    total_ticks: u64,
    system2_plans_published: u64,
    system1_chunks_stitched: u64,
    rtc_prefix_steps_preserved: u64,
    rtc_transition_steps_blended: u64,
    stale_plan_ticks: u64,
    safety_clamp_events: u64,
    emergency_stop_ticks: u64,
    max_tick_jitter_ms: f64,
    sum_tick_jitter_ms: f64,
    jitter_samples: u64,
}

impl AsyncDualSystemCoordinator {
    /// Default multiplicative velocity damping factor applied per tick during stale-plan fallback.
    pub const DEFAULT_STALE_DAMPING: f32 = 0.85;

    /// Creates a validated [`AsyncDualSystemCoordinator`].
    pub fn new(
        safety: ActionSafetySpec,
        rtc_config: RtcChunkConfig,
        nominal_tick_ms: f64,
        max_stale_ms: f64,
    ) -> ServeResult<Self> {
        safety.validate()?;
        rtc_config.validate()?;
        if !nominal_tick_ms.is_finite() || nominal_tick_ms <= 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "nominal_tick_ms must be finite and > 0",
            });
        }
        if !max_stale_ms.is_finite() || max_stale_ms < 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "max_stale_ms must be finite and >= 0",
            });
        }
        let action_dim = safety.action_dim;
        Ok(Self {
            safety,
            rtc_config,
            nominal_tick_ms,
            max_stale_ms,
            stale_damping_factor: Self::DEFAULT_STALE_DAMPING,
            latest_plan: None,
            active_chunk: Vec::new(),
            active_chunk_clamped: Vec::new(),
            active_chunk_plan_epoch: 0,
            chunk_cursor: 0,
            last_emitted_action: vec![0.0; action_dim],
            last_tick_ms: None,
            total_ticks: 0,
            system2_plans_published: 0,
            system1_chunks_stitched: 0,
            rtc_prefix_steps_preserved: 0,
            rtc_transition_steps_blended: 0,
            stale_plan_ticks: 0,
            safety_clamp_events: 0,
            emergency_stop_ticks: 0,
            max_tick_jitter_ms: 0.0,
            sum_tick_jitter_ms: 0.0,
            jitter_samples: 0,
        })
    }

    /// Configures the multiplicative damping factor (`0.0..=1.0`) applied when a plan goes stale.
    pub fn with_stale_damping(mut self, factor: f32) -> ServeResult<Self> {
        if !factor.is_finite() || !(0.0..=1.0).contains(&factor) {
            return Err(ServeError::InvalidConfig {
                reason: "stale_damping_factor must be in 0.0..=1.0",
            });
        }
        self.stale_damping_factor = factor;
        Ok(self)
    }

    /// Toggles the hardware emergency-stop flag.
    #[inline]
    pub fn set_emergency_stop(&mut self, enabled: bool) {
        self.safety.emergency_stop = enabled;
    }

    /// Returns the active [`ActionSafetySpec`].
    #[inline]
    pub fn safety_spec(&self) -> ActionSafetySpec {
        self.safety
    }

    /// Returns the latest published System 2 latent plan, if any.
    #[inline]
    pub fn latest_plan(&self) -> Option<&System2LatentPlan> {
        self.latest_plan.as_ref()
    }

    /// Returns the currently staged RTC action chunk.
    #[inline]
    pub fn active_chunk(&self) -> &[Vec<f32>] {
        &self.active_chunk
    }

    /// Returns the next step index to execute inside `active_chunk`.
    #[inline]
    pub fn chunk_cursor(&self) -> usize {
        self.chunk_cursor
    }

    /// Publishes a fresh System 2 latent plan asynchronously (e.g., at 7–9 Hz).
    pub fn publish_system2_plan(&mut self, plan: System2LatentPlan) -> ServeResult<()> {
        if !plan.issued_at_ms.is_finite() || plan.issued_at_ms < 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "System2LatentPlan.issued_at_ms must be finite and >= 0.0",
            });
        }
        if plan.latent_goal.is_empty() || !plan.latent_goal.iter().all(|v| v.is_finite()) {
            return Err(ServeError::InvalidConfig {
                reason: "System2LatentPlan.latent_goal must be non-empty and finite",
            });
        }
        if let Some(prev) = &self.latest_plan {
            if plan.epoch <= prev.epoch {
                return Err(ServeError::InvalidConfig {
                    reason: "System2LatentPlan.epoch must strictly increase",
                });
            }
            if plan.issued_at_ms < prev.issued_at_ms {
                return Err(ServeError::InvalidConfig {
                    reason: "System2LatentPlan.issued_at_ms must be monotonically non-decreasing",
                });
            }
        }
        self.latest_plan = Some(plan);
        self.system2_plans_published += 1;
        Ok(())
    }

    /// Submits a newly generated System 1 action chunk and performs Real-Time Chunking (RTC)
    /// stitching against the remaining unexecuted tail of the previous chunk:
    /// - `0..committed_prefix_len`: preserves already-committed actions identically.
    /// - `committed_prefix_len..committed_prefix_len + inference_delay_steps`: smoothly blends
    ///   old vs new trajectory with exponential soft-mask decay $w_k = \exp(-\lambda k)$.
    /// - Remainder: adopts the fresh trajectory and enforces `ActionSafetySpec`.
    pub fn submit_system1_chunk(
        &mut self,
        plan_epoch: u64,
        raw_chunk: &[Vec<f32>],
        now_ms: f64,
    ) -> ServeResult<()> {
        if !now_ms.is_finite() || now_ms < 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "submit_system1_chunk now_ms must be finite and >= 0.0",
            });
        }
        if raw_chunk.len() != self.rtc_config.chunk_horizon {
            return Err(ServeError::InvalidConfig {
                reason: "raw_chunk length must equal RtcChunkConfig.chunk_horizon",
            });
        }
        for step in raw_chunk {
            if step.len() != self.safety.action_dim || !step.iter().all(|v| v.is_finite()) {
                return Err(ServeError::InvalidConfig {
                    reason: "each action in raw_chunk must match action_dim and be finite",
                });
            }
        }

        let prev_remaining: &[Vec<f32>] = if self.chunk_cursor < self.active_chunk.len() {
            &self.active_chunk[self.chunk_cursor..]
        } else {
            &[]
        };

        let prefix_len = self.rtc_config.committed_prefix_len;
        let blend_end = prefix_len.saturating_add(self.rtc_config.inference_delay_steps);
        let lambda = self.rtc_config.soft_mask_decay as f64;
        let dim = self.safety.action_dim;

        let mut stitched = Vec::with_capacity(raw_chunk.len());
        let mut stitched_clamped = Vec::with_capacity(raw_chunk.len());
        let mut running_prev = self.last_emitted_action.clone();

        for (k, raw_step) in raw_chunk.iter().enumerate() {
            let candidate = if !prev_remaining.is_empty() && k < prefix_len && k < prev_remaining.len() {
                self.rtc_prefix_steps_preserved += 1;
                prev_remaining[k].clone()
            } else if !prev_remaining.is_empty() && k >= prefix_len && k < blend_end {
                let old_step = prev_remaining
                    .get(k)
                    .or_else(|| prev_remaining.last())
                    .unwrap_or(&running_prev);
                let blend_step = (k - prefix_len + 1) as f64;
                let w_old = (-lambda * blend_step).exp();
                let w_new = 1.0 - w_old;
                let mut blended = Vec::with_capacity(dim);
                for d in 0..dim {
                    let val = w_old * (old_step[d] as f64) + w_new * (raw_step[d] as f64);
                    blended.push(val as f32);
                }
                self.rtc_transition_steps_blended += 1;
                blended
            } else {
                raw_step.clone()
            };

            let (safe_step, clamped) = if self.safety.emergency_stop {
                (vec![0.0; dim], true)
            } else {
                self.clamp_action_step(&running_prev, &candidate)
            };
            running_prev.clone_from(&safe_step);
            stitched.push(safe_step);
            stitched_clamped.push(clamped);
        }

        self.active_chunk = stitched;
        self.active_chunk_clamped = stitched_clamped;
        self.active_chunk_plan_epoch = plan_epoch;
        self.chunk_cursor = 0;
        self.system1_chunks_stitched += 1;
        Ok(())
    }

    /// Executes one high-frequency System 1 control tick at `now_ms`, enforcing e-stop,
    /// stale-plan watchdog damping, and velocity/magnitude safety envelopes.
    pub fn control_tick(&mut self, now_ms: f64) -> ServeResult<DualSystemTickOutput> {
        if !now_ms.is_finite() || now_ms < 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "control_tick now_ms must be finite and >= 0.0",
            });
        }
        let tick_jitter_ms = if let Some(prev_ms) = self.last_tick_ms {
            if now_ms < prev_ms {
                return Err(ServeError::InvalidConfig {
                    reason: "control_tick now_ms must be monotonically non-decreasing",
                });
            }
            let dt = now_ms - prev_ms;
            let jitter = (dt - self.nominal_tick_ms).abs();
            if jitter > self.max_tick_jitter_ms {
                self.max_tick_jitter_ms = jitter;
            }
            self.sum_tick_jitter_ms += jitter;
            self.jitter_samples += 1;
            jitter
        } else {
            0.0
        };
        self.last_tick_ms = Some(now_ms);
        self.total_ticks += 1;

        let (active_plan_epoch, plan_age_ms, stale_plan_fallback) = match &self.latest_plan {
            Some(plan) => {
                let age = (now_ms - plan.issued_at_ms).max(0.0);
                (plan.epoch, age, age > self.max_stale_ms)
            }
            None => (self.active_chunk_plan_epoch, 0.0, true),
        };

        if self.safety.emergency_stop {
            self.emergency_stop_ticks += 1;
            let zero_action = vec![0.0; self.safety.action_dim];
            self.last_emitted_action.clone_from(&zero_action);
            return Ok(DualSystemTickOutput {
                action: zero_action,
                active_plan_epoch,
                plan_age_ms,
                stale_plan_fallback,
                emergency_stopped: true,
                clamped_by_safety: true,
                chunk_step_idx: self.chunk_cursor,
                tick_jitter_ms,
            });
        }

        if stale_plan_fallback {
            self.stale_plan_ticks += 1;
            let damped_target: Vec<f32> = self
                .last_emitted_action
                .iter()
                .map(|&v| v * self.stale_damping_factor)
                .collect();
            let (safe_action, clamped) =
                self.clamp_action_step(&self.last_emitted_action, &damped_target);
            if clamped {
                self.safety_clamp_events += 1;
            }
            self.last_emitted_action.clone_from(&safe_action);
            return Ok(DualSystemTickOutput {
                action: safe_action,
                active_plan_epoch,
                plan_age_ms,
                stale_plan_fallback: true,
                emergency_stopped: false,
                clamped_by_safety: clamped,
                chunk_step_idx: self.chunk_cursor,
                tick_jitter_ms,
            });
        }

        let (raw_target, chunk_step_idx, pre_clamped) = if self.chunk_cursor < self.active_chunk.len() {
            let idx = self.chunk_cursor;
            self.chunk_cursor += 1;
            let was_clamped = self.active_chunk_clamped.get(idx).copied().unwrap_or(false);
            (self.active_chunk[idx].clone(), idx, was_clamped)
        } else {
            // Chunk underrun: safely damp velocity toward zero until the next S1 chunk arrives.
            let damped: Vec<f32> = self
                .last_emitted_action
                .iter()
                .map(|&v| v * self.stale_damping_factor)
                .collect();
            (damped, self.active_chunk.len(), false)
        };

        let (safe_action, tick_clamped) =
            self.clamp_action_step(&self.last_emitted_action, &raw_target);
        let clamped = pre_clamped || tick_clamped;
        if clamped {
            self.safety_clamp_events += 1;
        }
        self.last_emitted_action.clone_from(&safe_action);

        Ok(DualSystemTickOutput {
            action: safe_action,
            active_plan_epoch,
            plan_age_ms,
            stale_plan_fallback: false,
            emergency_stopped: false,
            clamped_by_safety: clamped,
            chunk_step_idx,
            tick_jitter_ms,
        })
    }

    /// Returns cumulative dual-system control, jitter, RTC, and safety telemetry.
    pub fn telemetry(&self) -> DualSystemTelemetry {
        let mean_tick_jitter_ms = if self.jitter_samples == 0 {
            0.0
        } else {
            self.sum_tick_jitter_ms / self.jitter_samples as f64
        };
        DualSystemTelemetry {
            total_ticks: self.total_ticks,
            system2_plans_published: self.system2_plans_published,
            system1_chunks_stitched: self.system1_chunks_stitched,
            rtc_prefix_steps_preserved: self.rtc_prefix_steps_preserved,
            rtc_transition_steps_blended: self.rtc_transition_steps_blended,
            stale_plan_ticks: self.stale_plan_ticks,
            safety_clamp_events: self.safety_clamp_events,
            emergency_stop_ticks: self.emergency_stop_ticks,
            max_tick_jitter_ms: self.max_tick_jitter_ms,
            mean_tick_jitter_ms,
        }
    }

    fn clamp_action_step(&self, prev: &[f32], target: &[f32]) -> (Vec<f32>, bool) {
        let mut out = Vec::with_capacity(self.safety.action_dim);
        let mut clamped = false;
        let max_delta = self.safety.max_delta_per_tick;
        let max_abs = self.safety.max_abs_action;

        for (&p, &t) in prev.iter().zip(target.iter()) {
            let delta = (t - p).clamp(-max_delta, max_delta);
            let step_clamped = p + delta;
            let final_val = step_clamped.clamp(-max_abs, max_abs);
            if (final_val - t).abs() > 1e-6 {
                clamped = true;
            }
            out.push(final_val);
        }
        (out, clamped)
    }
}

// ============================================================================
// 5. UnifiedAsrStreamController & AsrStreamSession
//    (Parakeet-TDT / Moonshine v2 / Uni-ASR / FireRedASR2S / Moshi Barge-In)
// ============================================================================

/// Execution mode for single-checkpoint offline vs low-latency streaming ASR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrExecutionMode {
    /// Full bidirectional acoustic context without sliding-window eviction.
    OfflineFullContext,
    /// Low-latency streaming mode with bounded ergodic sliding-window memory.
    StreamingLowLatency {
        chunk_ms: u32,
        right_lookahead_frames: usize,
        ergodic_window_frames: usize,
    },
}

impl AsrExecutionMode {
    /// Validates streaming window invariants.
    pub fn validate(&self) -> ServeResult<()> {
        if let Self::StreamingLowLatency {
            chunk_ms,
            right_lookahead_frames,
            ergodic_window_frames,
        } = *self
        {
            if chunk_ms == 0 {
                return Err(ServeError::InvalidConfig {
                    reason: "StreamingLowLatency.chunk_ms must be > 0",
                });
            }
            if ergodic_window_frames == 0 {
                return Err(ServeError::InvalidConfig {
                    reason: "StreamingLowLatency.ergodic_window_frames must be > 0",
                });
            }
            if right_lookahead_frames > ergodic_window_frames {
                return Err(ServeError::InvalidConfig {
                    reason: "right_lookahead_frames cannot exceed ergodic_window_frames",
                });
            }
        }
        Ok(())
    }
}

/// Spectral energy Voice Activity Detection (VAD) state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrVadState {
    Silence,
    SpeechActive,
    EndpointDetected,
}

/// One acoustic feature frame stored in the ASR session buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticFrame {
    pub frame_idx: usize,
    pub features: Vec<f32>,
    pub rms_energy: f32,
    pub is_speech: bool,
}

/// Token emitted via Token-and-Duration Transducer (TDT) decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TdtEmittedToken {
    pub token_id: u32,
    pub start_frame: usize,
    pub duration_skip: usize,
}

/// Summary returned after pushing a batch of acoustic frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsrFramePushReport {
    pub frames_pushed: usize,
    pub buffered_frames: usize,
    pub total_frames_ingested: usize,
    pub speech_frames_in_batch: usize,
    pub endpoint_triggered: bool,
    pub vad_state: AsrVadState,
    pub latest_rms_energy: f32,
}

/// Copy-on-Write cursor snapshot for lossless Moshi full-duplex barge-in rollback.
#[derive(Debug, Clone)]
struct AsrCursorSnapshot {
    mode: AsrExecutionMode,
    frame_cursor: usize,
    emitted_token_len: usize,
    total_frames_ingested: usize,
    vad_state: AsrVadState,
    consecutive_silent_frames: usize,
    buffered_frames_cow: Arc<Vec<AcousticFrame>>,
    tdt_steps: usize,
    total_duration_skipped: usize,
}

/// Per-stream unified ASR session supporting live Offline <-> Streaming mode switching,
/// ergodic sliding-window frame storage, spectral energy VAD endpointing, TDT duration-skip
/// cursor advancement, and atomic CoW barge-in rollback.
#[derive(Debug, Clone)]
pub struct AsrStreamSession {
    session_id: u64,
    mode: AsrExecutionMode,
    vad_energy_threshold: f32,
    vad_hangover_frames: usize,
    vad_state: AsrVadState,
    consecutive_silent_frames: usize,
    endpoint_events: usize,
    frame_buffer: VecDeque<AcousticFrame>,
    total_frames_ingested: usize,
    frame_cursor: usize,
    emitted_tokens: Vec<TdtEmittedToken>,
    tdt_steps: usize,
    total_duration_skipped: usize,
    next_snapshot_id: u64,
    snapshots: BTreeMap<u64, AsrCursorSnapshot>,
    barge_in_rollbacks: usize,
}

impl AsrStreamSession {
    /// Default consecutive silent frames after active speech required to declare an endpoint.
    pub const DEFAULT_VAD_HANGOVER_FRAMES: usize = 3;

    /// Creates a new [`AsrStreamSession`].
    pub fn new(
        session_id: u64,
        mode: AsrExecutionMode,
        vad_energy_threshold: f32,
    ) -> ServeResult<Self> {
        mode.validate()?;
        if !vad_energy_threshold.is_finite() || vad_energy_threshold < 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "vad_energy_threshold must be finite and >= 0.0",
            });
        }
        Ok(Self {
            session_id,
            mode,
            vad_energy_threshold,
            vad_hangover_frames: Self::DEFAULT_VAD_HANGOVER_FRAMES,
            vad_state: AsrVadState::Silence,
            consecutive_silent_frames: 0,
            endpoint_events: 0,
            frame_buffer: VecDeque::new(),
            total_frames_ingested: 0,
            frame_cursor: 0,
            emitted_tokens: Vec::new(),
            tdt_steps: 0,
            total_duration_skipped: 0,
            next_snapshot_id: 1,
            snapshots: BTreeMap::new(),
            barge_in_rollbacks: 0,
        })
    }

    /// Configures consecutive silent frames required to trigger VAD endpointing.
    pub fn with_vad_hangover_frames(mut self, hangover_frames: usize) -> ServeResult<Self> {
        if hangover_frames == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "vad_hangover_frames must be >= 1",
            });
        }
        self.vad_hangover_frames = hangover_frames;
        Ok(self)
    }

    /// Returns the session identifier.
    #[inline]
    pub fn session_id(&self) -> u64 {
        self.session_id
    }

    /// Returns the active [`AsrExecutionMode`].
    #[inline]
    pub fn mode(&self) -> AsrExecutionMode {
        self.mode
    }

    /// Returns the configured spectral energy VAD threshold.
    #[inline]
    pub fn vad_energy_threshold(&self) -> f32 {
        self.vad_energy_threshold
    }

    /// Returns current VAD state.
    #[inline]
    pub fn vad_state(&self) -> AsrVadState {
        self.vad_state
    }

    /// Returns the number of acoustic frames currently retained in memory.
    #[inline]
    pub fn buffered_frame_count(&self) -> usize {
        self.frame_buffer.len()
    }

    /// Returns total acoustic frames ingested on the active timeline.
    #[inline]
    pub fn total_frames_ingested(&self) -> usize {
        self.total_frames_ingested
    }

    /// Returns the current TDT acoustic frame cursor.
    #[inline]
    pub fn frame_cursor(&self) -> usize {
        self.frame_cursor
    }

    /// Returns all committed TDT tokens on the active timeline.
    #[inline]
    pub fn emitted_tokens(&self) -> &[TdtEmittedToken] {
        &self.emitted_tokens
    }

    /// Returns the count of completed barge-in rollbacks.
    #[inline]
    pub fn barge_in_rollbacks(&self) -> usize {
        self.barge_in_rollbacks
    }

    /// Returns the count of VAD endpoint events detected.
    #[inline]
    pub fn endpoint_events(&self) -> usize {
        self.endpoint_events
    }

    /// Returns average frames skipped per committed TDT step (1.0 when no steps committed).
    pub fn mean_tdt_duration_skip(&self) -> f64 {
        if self.tdt_steps == 0 {
            1.0
        } else {
            self.total_duration_skipped as f64 / self.tdt_steps as f64
        }
    }

    /// Performs single-checkpoint live switching between OfflineFullContext and
    /// StreamingLowLatency. When switching into streaming mode, immediately trims the frame
    /// buffer to `<= ergodic_window_frames`.
    pub fn set_mode(&mut self, new_mode: AsrExecutionMode) -> ServeResult<()> {
        new_mode.validate()?;
        self.mode = new_mode;
        if let AsrExecutionMode::StreamingLowLatency {
            ergodic_window_frames,
            ..
        } = new_mode
        {
            while self.frame_buffer.len() > ergodic_window_frames {
                self.frame_buffer.pop_front();
            }
        }
        Ok(())
    }

    /// Ingests acoustic feature frames, evaluates spectral RMS VAD endpointing, and enforces
    /// `buffered_frame_count() <= ergodic_window_frames` in streaming mode.
    pub fn push_acoustic_frames(
        &mut self,
        frames: &[Vec<f32>],
    ) -> ServeResult<AsrFramePushReport> {
        for frame in frames {
            if frame.is_empty() || !frame.iter().all(|v| v.is_finite()) {
                return Err(ServeError::InvalidConfig {
                    reason: "acoustic frames must be non-empty and finite",
                });
            }
        }

        let mut speech_frames_in_batch = 0usize;
        let mut endpoint_triggered = false;
        let mut latest_rms_energy = 0.0_f32;

        for frame in frames {
            let sum_sq: f64 = frame.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let rms = (sum_sq / frame.len() as f64).sqrt() as f32;
            latest_rms_energy = rms;
            let is_speech = rms >= self.vad_energy_threshold;

            if is_speech {
                speech_frames_in_batch += 1;
                self.consecutive_silent_frames = 0;
                self.vad_state = AsrVadState::SpeechActive;
            } else {
                self.consecutive_silent_frames += 1;
                if self.vad_state == AsrVadState::SpeechActive
                    && self.consecutive_silent_frames >= self.vad_hangover_frames
                {
                    self.vad_state = AsrVadState::EndpointDetected;
                    self.endpoint_events += 1;
                    endpoint_triggered = true;
                } else if self.vad_state == AsrVadState::EndpointDetected {
                    self.vad_state = AsrVadState::Silence;
                }
            }

            let frame_idx = self.total_frames_ingested;
            self.total_frames_ingested += 1;
            self.frame_buffer.push_back(AcousticFrame {
                frame_idx,
                features: frame.clone(),
                rms_energy: rms,
                is_speech,
            });

            if let AsrExecutionMode::StreamingLowLatency {
                ergodic_window_frames,
                ..
            } = self.mode
            {
                while self.frame_buffer.len() > ergodic_window_frames {
                    self.frame_buffer.pop_front();
                }
            }
        }

        Ok(AsrFramePushReport {
            frames_pushed: frames.len(),
            buffered_frames: self.frame_buffer.len(),
            total_frames_ingested: self.total_frames_ingested,
            speech_frames_in_batch,
            endpoint_triggered,
            vad_state: self.vad_state,
            latest_rms_energy,
        })
    }

    /// Commits a Token-and-Duration Transducer (TDT) step, recording `token_id` and advancing the
    /// acoustic frame cursor by `duration_skip` frames (`>= 0`). Returns the new frame cursor.
    pub fn commit_tdt_step(
        &mut self,
        token_id: u32,
        duration_skip: usize,
    ) -> ServeResult<usize> {
        let next_cursor =
            self.frame_cursor
                .checked_add(duration_skip)
                .ok_or(ServeError::InvalidConfig {
                    reason: "TDT frame cursor overflow",
                })?;
        if next_cursor > self.total_frames_ingested {
            return Err(ServeError::InvalidConfig {
                reason: "TDT frame cursor cannot advance past ingested acoustic frames",
            });
        }
        self.emitted_tokens.push(TdtEmittedToken {
            token_id,
            start_frame: self.frame_cursor,
            duration_skip,
        });
        self.frame_cursor = next_cursor;
        self.tdt_steps += 1;
        self.total_duration_skipped += duration_skip;
        Ok(self.frame_cursor)
    }

    /// Advances the frame cursor on a TDT blank emission (`duration_skip >= 1`).
    pub fn commit_tdt_blank(&mut self, duration_skip: usize) -> ServeResult<usize> {
        if duration_skip == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "TDT blank emission must advance by duration_skip >= 1",
            });
        }
        let next_cursor =
            self.frame_cursor
                .checked_add(duration_skip)
                .ok_or(ServeError::InvalidConfig {
                    reason: "TDT frame cursor overflow",
                })?;
        if next_cursor > self.total_frames_ingested {
            return Err(ServeError::InvalidConfig {
                reason: "TDT frame cursor cannot advance past ingested acoustic frames",
            });
        }
        self.frame_cursor = next_cursor;
        self.tdt_steps += 1;
        self.total_duration_skipped += duration_skip;
        Ok(self.frame_cursor)
    }

    /// Captures an atomic Copy-on-Write snapshot of the acoustic buffer, VAD state, TDT cursor,
    /// and emitted token prefix for full-duplex barge-in rollback.
    pub fn snapshot_cursor(&mut self) -> u64 {
        let snapshot_id = self.next_snapshot_id;
        self.next_snapshot_id += 1;
        let frames_vec: Vec<AcousticFrame> = self.frame_buffer.iter().cloned().collect();
        self.snapshots.insert(
            snapshot_id,
            AsrCursorSnapshot {
                mode: self.mode,
                frame_cursor: self.frame_cursor,
                emitted_token_len: self.emitted_tokens.len(),
                total_frames_ingested: self.total_frames_ingested,
                vad_state: self.vad_state,
                consecutive_silent_frames: self.consecutive_silent_frames,
                buffered_frames_cow: Arc::new(frames_vec),
                tdt_steps: self.tdt_steps,
                total_duration_skipped: self.total_duration_skipped,
            },
        );
        snapshot_id
    }

    /// Atomically rolls back cursor, emitted tokens, VAD state, mode, and CoW acoustic buffer to
    /// `snapshot_id` upon user barge-in.
    pub fn rollback_barge_in(&mut self, snapshot_id: u64) -> ServeResult<()> {
        let snap = self
            .snapshots
            .get(&snapshot_id)
            .cloned()
            .ok_or(ServeError::SnapshotNotFound { snapshot_id })?;

        self.mode = snap.mode;
        self.frame_cursor = snap.frame_cursor;
        self.emitted_tokens.truncate(snap.emitted_token_len);
        self.total_frames_ingested = snap.total_frames_ingested;
        self.vad_state = snap.vad_state;
        self.consecutive_silent_frames = snap.consecutive_silent_frames;
        self.frame_buffer = VecDeque::from((*snap.buffered_frames_cow).clone());
        self.tdt_steps = snap.tdt_steps;
        self.total_duration_skipped = snap.total_duration_skipped;
        self.snapshots.retain(|&id, _| id <= snapshot_id);
        self.barge_in_rollbacks += 1;
        Ok(())
    }
}

/// Aggregate telemetry across all sessions managed by [`UnifiedAsrStreamController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsrControllerTelemetry {
    pub active_sessions: usize,
    pub total_buffered_frames: usize,
    pub total_emitted_tokens: usize,
    pub total_barge_in_rollbacks: usize,
    pub total_endpoint_events: usize,
}

/// Multi-session unified ASR stream controller managing single-checkpoint Offline/Streaming
/// sessions, ergodic sliding windows, VAD endpointing, TDT decoding, and CoW barge-in rollbacks.
#[derive(Debug, Clone)]
pub struct UnifiedAsrStreamController {
    default_mode: AsrExecutionMode,
    default_vad_energy_threshold: f32,
    sessions: BTreeMap<u64, AsrStreamSession>,
}

impl UnifiedAsrStreamController {
    /// Creates a [`UnifiedAsrStreamController`] with default mode and spectral energy VAD threshold.
    pub fn new(
        default_mode: AsrExecutionMode,
        default_vad_energy_threshold: f32,
    ) -> ServeResult<Self> {
        default_mode.validate()?;
        if !default_vad_energy_threshold.is_finite() || default_vad_energy_threshold < 0.0 {
            return Err(ServeError::InvalidConfig {
                reason: "default_vad_energy_threshold must be finite and >= 0.0",
            });
        }
        Ok(Self {
            default_mode,
            default_vad_energy_threshold,
            sessions: BTreeMap::new(),
        })
    }

    /// Opens a new session using the controller's default mode and VAD threshold.
    pub fn open_session(&mut self, session_id: u64) -> ServeResult<&mut AsrStreamSession> {
        self.open_session_with_mode(
            session_id,
            self.default_mode,
            self.default_vad_energy_threshold,
        )
    }

    /// Opens a new session with explicit execution mode and VAD threshold.
    pub fn open_session_with_mode(
        &mut self,
        session_id: u64,
        mode: AsrExecutionMode,
        vad_energy_threshold: f32,
    ) -> ServeResult<&mut AsrStreamSession> {
        if self.sessions.contains_key(&session_id) {
            return Err(ServeError::InvalidConfig {
                reason: "ASR session_id already exists",
            });
        }
        let session = AsrStreamSession::new(session_id, mode, vad_energy_threshold)?;
        self.sessions.insert(session_id, session);
        self.sessions
            .get_mut(&session_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "failed to retrieve newly opened ASR session",
            })
    }

    /// Returns an immutable reference to an open session.
    pub fn session(&self, session_id: u64) -> ServeResult<&AsrStreamSession> {
        self.sessions
            .get(&session_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown ASR session_id",
            })
    }

    /// Returns a mutable reference to an open session.
    pub fn session_mut(&mut self, session_id: u64) -> ServeResult<&mut AsrStreamSession> {
        self.sessions
            .get_mut(&session_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown ASR session_id",
            })
    }

    /// Closes and removes a session.
    pub fn close_session(&mut self, session_id: u64) -> ServeResult<AsrStreamSession> {
        self.sessions
            .remove(&session_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown ASR session_id",
            })
    }

    /// Live-switches execution mode on `session_id`.
    pub fn set_mode(&mut self, session_id: u64, mode: AsrExecutionMode) -> ServeResult<()> {
        self.session_mut(session_id)?.set_mode(mode)
    }

    /// Pushes acoustic frames into `session_id`.
    pub fn push_acoustic_frames(
        &mut self,
        session_id: u64,
        frames: &[Vec<f32>],
    ) -> ServeResult<AsrFramePushReport> {
        self.session_mut(session_id)?.push_acoustic_frames(frames)
    }

    /// Commits a TDT step on `session_id`.
    pub fn commit_tdt_step(
        &mut self,
        session_id: u64,
        token_id: u32,
        duration_skip: usize,
    ) -> ServeResult<usize> {
        self.session_mut(session_id)?
            .commit_tdt_step(token_id, duration_skip)
    }

    /// Takes an atomic CoW barge-in snapshot on `session_id`.
    pub fn snapshot_cursor(&mut self, session_id: u64) -> ServeResult<u64> {
        Ok(self.session_mut(session_id)?.snapshot_cursor())
    }

    /// Performs lossless barge-in rollback to `snapshot_id` on `session_id`.
    pub fn rollback_barge_in(&mut self, session_id: u64, snapshot_id: u64) -> ServeResult<()> {
        self.session_mut(session_id)?.rollback_barge_in(snapshot_id)
    }

    /// Returns aggregate telemetry across all active ASR sessions.
    pub fn telemetry(&self) -> AsrControllerTelemetry {
        let mut total_buffered_frames = 0;
        let mut total_emitted_tokens = 0;
        let mut total_barge_in_rollbacks = 0;
        let mut total_endpoint_events = 0;
        for s in self.sessions.values() {
            total_buffered_frames += s.buffered_frame_count();
            total_emitted_tokens += s.emitted_tokens().len();
            total_barge_in_rollbacks += s.barge_in_rollbacks();
            total_endpoint_events += s.endpoint_events();
        }
        AsrControllerTelemetry {
            active_sessions: self.sessions.len(),
            total_buffered_frames,
            total_emitted_tokens,
            total_barge_in_rollbacks,
            total_endpoint_events,
        }
    }
}
