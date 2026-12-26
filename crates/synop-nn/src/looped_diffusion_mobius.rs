//! L3 Neural Primitives for Looped Diffusion, Flow-Maps, Knowledge-Reasoning Decoupling
//! (`Intern-S2-Mobius` / `Mobius-v0`), Real-Time Chunking (RTC), and TaylorSeer Caching.
//!
//! Pure-Rust `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()` / `.expect()`
//! in production paths:
//! 1. [`TransportFormulation`] & [`FlowMapConditioner`]: Unified conditioning for Rectified Flow,
//!    MeanFlow `(t, r)`, Shortcut Flow `(t, d)`, Diffusion Forcing (per-frame `t`), and Flow-SDE
//!    exploration via dual sinusoidal Fourier embeddings + `Linear -> SiLU -> Linear`.
//! 2. [`LoopedDiTBlock`] & [`LoopedDiTConfig`]: Shared-weight Looped Diffusion Transformer with
//!    loop-conditioned `synop_compute::adaln_rmsnorm`, **Self-Modulating Attention** (content-gated
//!    attention output preventing cross-loop feature collapse), SwiGLU/GELU FFN, and optional deep
//!    supervision trajectory collection across `K` iterations.
//! 3. [`DualLoopStateCarry`]: Bounded sigmoid-gated Horizontal (outer denoising step `t`) and
//!    Vertical (inner depth loop `k`) latent state carry for doubly iterative masked diffusion.
//! 4. [`LatentCycleShiftSchedule`]: Exact circular frame-axis shift/unshift (`[B, F, S, D]`)
//!    for seamless looping video generation (bit-exact `unshift(shift(x, k), k) == x`).
//! 5. [`SharedMemoryFfnPool`], [`MobiusBackwardResidual`], & [`MobiusDecoupledBlock`]:
//!    Knowledge-Reasoning Decoupled architecture coupling `M` independent Self-Attention Reasoners
//!    with ONE shared top-`k` FFN memory pool and gated Indirect Backward Residual carrier fusion.
//! 6. [`RtcChunkStitcher`]: Physical Intelligence Real-Time Chunking prefix-preserving inpainting
//!    blender (bit-exact committed prefix + exponential soft-mask transition + clean suffix) and
//!    Training-Time RTC prefix mask builder.
//! 7. [`FeatureCacheForecaster`] & [`TaylorSeerForecaster`]: Dyn-compatible L3 trait and `k`-th
//!    order (`1..=3`) Newton divided-difference feature forecaster for zero-training step skipping.

use std::sync::Arc;

use synop_compute::{
    activation, adaln_rmsnorm, add, binary_broadcast, cat_dim, i32_tensor_from_slice,
    moe_topk_permute_fwd, moe_unpermute_combine_fwd, mul, roll, slice_dim, softmax, sub, sum_dim,
    swiglu, ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult,
    DenseTensor,
};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, UnaryModule,
};
use crate::moe::SwiGluExpertBank;
use crate::universal_attn::{
    gated_residual, AttentionMaskMode, PositionEncodingKind, UniversalAttention,
    UniversalAttentionConfig,
};

// ============================================================================
// 1. TransportFormulation & FlowMapConditioner
// ============================================================================

/// Transport / generative flow formulation specifying conditioning semantics for
/// [`FlowMapConditioner`].
#[derive(Clone, Debug, PartialEq)]
pub enum TransportFormulation {
    /// Standard Rectified Flow / Flow Matching (`x_t = (1 - t) x_0 + t eps`).
    RectifiedFlow,
    /// MeanFlow average-velocity conditioning over interval `[r, t]` with `0 <= r <= t <= 1`.
    MeanFlow { r_t_ratio: f32 },
    /// Shortcut Models conditioning over `(t, d)` with positive step size `d > 0`.
    ShortcutFlow { step_size_d: f32 },
    /// Diffusion Forcing with independent per-frame noise levels `per_frame_t` in `[0, 1]`.
    DiffusionForcing { per_frame_t: Vec<f32> },
    /// Flow-SDE stochastic exploration with non-negative diffusion scale `sigma_scale >= 0`.
    FlowSdeExploration { sigma_scale: f32 },
}

impl TransportFormulation {
    /// Validates the formulation's own configuration parameters.
    pub fn validate(&self) -> ComputeResult<()> {
        match self {
            Self::RectifiedFlow => Ok(()),
            Self::MeanFlow { r_t_ratio } => {
                if !r_t_ratio.is_finite() || *r_t_ratio < 0.0 || *r_t_ratio > 1.0 {
                    return Err(ComputeError::InvalidArgument(
                        "MeanFlow requires finite r_t_ratio in [0, 1]",
                    ));
                }
                Ok(())
            }
            Self::ShortcutFlow { step_size_d } => {
                if !step_size_d.is_finite() || *step_size_d <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "ShortcutFlow requires finite step_size_d > 0",
                    ));
                }
                Ok(())
            }
            Self::DiffusionForcing { per_frame_t } => {
                if per_frame_t.is_empty() {
                    return Err(ComputeError::InvalidArgument(
                        "DiffusionForcing requires non-empty per_frame_t",
                    ));
                }
                for &tf in per_frame_t {
                    if !tf.is_finite() || !(0.0..=1.0).contains(&tf) {
                        return Err(ComputeError::InvalidArgument(
                            "DiffusionForcing per_frame_t values must be finite in [0, 1]",
                        ));
                    }
                }
                Ok(())
            }
            Self::FlowSdeExploration { sigma_scale } => {
                if !sigma_scale.is_finite() || *sigma_scale < 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "FlowSdeExploration requires finite sigma_scale >= 0",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Validates a batch pair `(t, r_or_d)` against this transport formulation's invariants.
    pub fn validate_conditioning_pair(&self, t: &[f32], r_or_d: &[f32]) -> ComputeResult<()> {
        self.validate()?;
        if t.is_empty() || t.len() != r_or_d.len() {
            return Err(ComputeError::InvalidArgument(
                "FlowMapConditioner requires non-empty equal-length (t, r_or_d) slices",
            ));
        }
        for (&ti, &si) in t.iter().zip(r_or_d.iter()) {
            if !ti.is_finite() || !si.is_finite() {
                return Err(ComputeError::InvalidArgument(
                    "FlowMapConditioner requires all (t, r_or_d) inputs to be finite",
                ));
            }
            match self {
                Self::MeanFlow { .. } => {
                    if !(0.0..=1.0).contains(&ti) || si < 0.0 || si > ti {
                        return Err(ComputeError::InvalidArgument(
                            "MeanFlow conditioning requires 0 <= r <= t <= 1",
                        ));
                    }
                }
                Self::ShortcutFlow { .. } => {
                    if !(0.0..=1.0).contains(&ti) || si <= 0.0 {
                        return Err(ComputeError::InvalidArgument(
                            "ShortcutFlow conditioning requires 0 <= t <= 1 and d > 0",
                        ));
                    }
                }
                Self::RectifiedFlow => {
                    if !(0.0..=1.0).contains(&ti) {
                        return Err(ComputeError::InvalidArgument(
                            "RectifiedFlow conditioning requires 0 <= t <= 1",
                        ));
                    }
                }
                Self::DiffusionForcing { .. } => {
                    if !(0.0..=1.0).contains(&ti) || !(0.0..=1.0).contains(&si) {
                        return Err(ComputeError::InvalidArgument(
                            "DiffusionForcing conditioning requires finite values in [0, 1]",
                        ));
                    }
                }
                Self::FlowSdeExploration { .. } => {
                    if !(0.0..=1.0).contains(&ti) || si < 0.0 {
                        return Err(ComputeError::InvalidArgument(
                            "FlowSdeExploration conditioning requires 0 <= t <= 1 and sigma >= 0",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Dual-channel sinusoidal Fourier + MLP conditioner mapping `(t, r_or_d)` into `[B, cond_dim]`
/// conditioning vectors across Rectified Flow, MeanFlow, Shortcut Flow, Diffusion Forcing, and
/// Flow-SDE formulations.
pub struct FlowMapConditioner {
    /// Sinusoidal Fourier embedding width per scalar channel (must be even > 0).
    pub freq_dim: usize,
    /// Output conditioning vector dimension (`> 0`).
    pub cond_dim: usize,
    /// Maximum sinusoidal period (default `10_000.0`).
    pub max_period: f32,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl FlowMapConditioner {
    pub fn new(
        ctx: &ComputeContext,
        freq_dim: usize,
        cond_dim: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if freq_dim == 0 || freq_dim % 2 != 0 || cond_dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "FlowMapConditioner requires even freq_dim > 0 and cond_dim > 0",
            ));
        }
        let fc1 = Linear::new_with_bias(ctx, 2 * freq_dim, cond_dim, rng)?;
        let fc2 = Linear::new_with_bias(ctx, cond_dim, cond_dim, rng)?;
        Ok(Self {
            freq_dim,
            cond_dim,
            max_period: 10_000.0,
            fc1,
            fc2,
        })
    }

    /// Derives default secondary conditioning values `r_or_d` from primary timesteps `t` and a
    /// [`TransportFormulation`] specification.
    pub fn derive_secondary_channel(
        t: &[f32],
        formulation: &TransportFormulation,
    ) -> ComputeResult<Vec<f32>> {
        formulation.validate()?;
        if t.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "FlowMapConditioner::derive_secondary_channel requires non-empty t",
            ));
        }
        for &ti in t {
            if !ti.is_finite() || !(0.0..=1.0).contains(&ti) {
                return Err(ComputeError::InvalidArgument(
                    "FlowMapConditioner::derive_secondary_channel requires finite t in [0, 1]",
                ));
            }
        }
        let secondary = match formulation {
            TransportFormulation::RectifiedFlow => vec![0.0f32; t.len()],
            TransportFormulation::MeanFlow { r_t_ratio } => {
                t.iter().map(|&ti| (ti * *r_t_ratio).clamp(0.0, ti)).collect()
            }
            TransportFormulation::ShortcutFlow { step_size_d } => vec![*step_size_d; t.len()],
            TransportFormulation::DiffusionForcing { per_frame_t } => {
                let mean_t = per_frame_t.iter().sum::<f32>() / (per_frame_t.len() as f32);
                vec![mean_t; t.len()]
            }
            TransportFormulation::FlowSdeExploration { sigma_scale } => vec![*sigma_scale; t.len()],
        };
        Ok(secondary)
    }

    fn write_sinusoidal(val: f32, half: usize, ln_max: f32, dst: &mut [f32]) {
        for i in 0..half {
            let freq = (-ln_max * (i as f32) / (half as f32)).exp();
            let arg = val * freq;
            dst[i] = arg.cos();
            dst[half + i] = arg.sin();
        }
    }

    /// Encodes `(t, r_or_d)` into `[B, cond_dim]` via sinusoidal Fourier embeddings followed by
    /// `Linear -> SiLU -> Linear`.
    pub fn forward(
        &self,
        ctx: &ComputeContext,
        t: &[f32],
        r_or_d: &[f32],
        formulation: &TransportFormulation,
    ) -> ComputeResult<DenseTensor> {
        self.forward_with_overlay(ctx, t, r_or_d, formulation, "", &NoopParamOverlay)
    }

    /// Overlay-aware variant of [`FlowMapConditioner::forward`].
    pub fn forward_with_overlay(
        &self,
        ctx: &ComputeContext,
        t: &[f32],
        r_or_d: &[f32],
        formulation: &TransportFormulation,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        formulation.validate_conditioning_pair(t, r_or_d)?;
        let b = t.len();
        let half = self.freq_dim / 2;
        let ln_max = self.max_period.ln();
        let in_dim = 2 * self.freq_dim;
        let mut feats = vec![0.0f32; b * in_dim];
        for bi in 0..b {
            let base = bi * in_dim;
            Self::write_sinusoidal(t[bi], half, ln_max, &mut feats[base..base + self.freq_dim]);
            Self::write_sinusoidal(
                r_or_d[bi],
                half,
                ln_max,
                &mut feats[base + self.freq_dim..base + in_dim],
            );
        }
        let emb = DenseTensor::from_f32_slice(ctx, &[b as i64, in_dim as i64], &feats)?;
        let h1 = self.fc1.forward_infer_with_overlay(
            ctx,
            &emb,
            &join_param_path(prefix, "fc1"),
            overlay,
        )?;
        let h1_act = activation(ctx, &h1, ActivationOp::Silu)?;
        self.fc2.forward_infer_with_overlay(
            ctx,
            &h1_act,
            &join_param_path(prefix, "fc2"),
            overlay,
        )
    }
}

impl Module for FlowMapConditioner {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.fc1.param_refs();
        v.extend(self.fc2.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.fc1.param_muts();
        v.extend(self.fc2.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self.fc1.named_parameters(&join_param_path(prefix, "fc1"));
        v.extend(self.fc2.named_parameters(&join_param_path(prefix, "fc2")));
        v
    }
}

// ============================================================================
// 2. LoopedDiTBlock (Looped-DiT + Self-Modulating Attention)
// ============================================================================

/// Configuration for [`LoopedDiTBlock`].
#[derive(Clone, Copy, Debug)]
pub struct LoopedDiTConfig {
    pub d_model: usize,
    pub d_cond: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    /// `true` = SwiGLU FFN (`mlp_gate`, `mlp_up`, `mlp_down`), `false` = GELU 2-layer FFN.
    pub use_swiglu: bool,
    pub qk_norm: bool,
    pub mask_mode: AttentionMaskMode,
    pub pos_encoding: PositionEncodingKind,
    pub norm_eps: f32,
}

impl LoopedDiTConfig {
    pub fn standard(d_model: usize, d_cond: usize, n_heads: usize, d_ff: usize) -> Self {
        Self {
            d_model,
            d_cond,
            n_heads,
            n_kv_heads: n_heads,
            d_ff,
            use_swiglu: true,
            qk_norm: true,
            mask_mode: AttentionMaskMode::Bidirectional,
            pos_encoding: PositionEncodingKind::None,
            norm_eps: 1e-6,
        }
    }
}

/// Shared-weight Looped Diffusion Transformer block featuring:
/// - Loop-conditioned AdaLN via fused Layer 1 [`synop_compute::adaln_rmsnorm`]
/// - **Self-Modulating Attention**: sigmoid content gate applied to attention output preventing
///   cross-loop representation collapse
/// - SwiGLU or GELU FFN with bounded residual modulation
/// - Deep supervision output collection across `K = cond_per_loop.len()` shared iterations
pub struct LoopedDiTBlock {
    pub cfg: LoopedDiTConfig,
    /// RMSNorm scale weight `[d_model]` for pre-attention `adaln_rmsnorm`.
    pub norm1_weight: DenseTensor,
    /// RMSNorm scale weight `[d_model]` for pre-FFN `adaln_rmsnorm`.
    pub norm2_weight: DenseTensor,
    /// Per-loop AdaLN modulation projection: `SiLU(cond_k) -> [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]`.
    pub ada_ln_proj: Linear,
    pub self_attn: UniversalAttention,
    /// Self-modulating attention output gate: `sigmoid(W_sm(h_mod1)) * attn_out`.
    pub self_mod_gate: Linear,
    pub mlp_gate: Option<Linear>,
    pub mlp_up: Linear,
    pub mlp_down: Linear,
}

impl LoopedDiTBlock {
    pub fn new(
        ctx: &ComputeContext,
        cfg: LoopedDiTConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0
            || cfg.d_cond == 0
            || cfg.n_heads == 0
            || cfg.n_kv_heads == 0
            || cfg.d_ff == 0
        {
            return Err(ComputeError::InvalidArgument(
                "LoopedDiTBlock dimensions must be > 0",
            ));
        }
        if cfg.d_model % cfg.n_heads != 0 || cfg.n_heads % cfg.n_kv_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "LoopedDiTBlock requires d_model % n_heads == 0 and n_heads % n_kv_heads == 0",
            ));
        }
        if !cfg.norm_eps.is_finite() || cfg.norm_eps < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "LoopedDiTBlock requires finite non-negative norm_eps",
            ));
        }

        let norm1_weight =
            DenseTensor::from_f32_slice(ctx, &[cfg.d_model as i64], &vec![1.0f32; cfg.d_model])?;
        let norm2_weight =
            DenseTensor::from_f32_slice(ctx, &[cfg.d_model as i64], &vec![1.0f32; cfg.d_model])?;
        let ada_ln_proj = Linear::new_with_bias(ctx, cfg.d_cond, 6 * cfg.d_model, rng)?;

        let attn_cfg = UniversalAttentionConfig {
            d_model: cfg.d_model,
            kv_in_dim: cfg.d_model,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.d_model / cfg.n_heads,
            mask_mode: cfg.mask_mode,
            pos_encoding: cfg.pos_encoding,
            qk_norm: cfg.qk_norm,
            qk_norm_eps: cfg.norm_eps,
            logit_softcap: None,
            use_bias: true,
        };
        let self_attn = UniversalAttention::new_gqa(ctx, &attn_cfg, rng)?;
        let self_mod_gate = Linear::new_with_bias(ctx, cfg.d_model, cfg.d_model, rng)?;

        let mlp_gate = if cfg.use_swiglu {
            Some(Linear::new(ctx, cfg.d_model, cfg.d_ff, rng)?)
        } else {
            None
        };
        let mlp_up = Linear::new_with_bias(ctx, cfg.d_model, cfg.d_ff, rng)?;
        let mlp_down = Linear::new_with_bias(ctx, cfg.d_ff, cfg.d_model, rng)?;

        Ok(Self {
            cfg,
            norm1_weight,
            norm2_weight,
            ada_ln_proj,
            self_attn,
            self_mod_gate,
            mlp_gate,
            mlp_up,
            mlp_down,
        })
    }

    /// Resets `ada_ln_proj` weight and bias to exact zeros (AdaLN-Zero identity initialization).
    pub fn zero_init_adaln(&mut self, ctx: &ComputeContext) -> ComputeResult<()> {
        self.ada_ln_proj = Linear {
            weight: DenseTensor::zeros_f32(
                ctx,
                &[(6 * self.cfg.d_model) as i64, self.cfg.d_cond as i64],
            )?,
            bias: Some(DenseTensor::zeros_f32(ctx, &[(6 * self.cfg.d_model) as i64])?),
            in_features: self.cfg.d_cond,
            out_features: 6 * self.cfg.d_model,
        };
        Ok(())
    }

    /// Executes one shared-weight DiT loop iteration with `adaln_rmsnorm` + Self-Modulating Attention.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_single_loop_with_overlay(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
        cond: &DenseTensor,
        mask: Option<&DenseTensor>,
        position_ids: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let hd = hidden.dims();
        if hidden.rank() != 3 || hd[2] != self.cfg.d_model {
            return Err(ComputeError::InvalidArgument(
                "LoopedDiTBlock expects 3D [B, S, d_model] hidden input",
            ));
        }
        let b = hd[0];
        let d = self.cfg.d_model;
        let cond_2d = match &cond.dims()[..cond.rank()] {
            [cb, cd] if *cb == b && *cd == self.cfg.d_cond => cond.clone(),
            [cb, 1, cd] if *cb == b && *cd == self.cfg.d_cond => {
                cond.reshape(&[b as i64, self.cfg.d_cond as i64])?
            }
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "LoopedDiTBlock cond must be [B, d_cond] or [B, 1, d_cond]",
                ));
            }
        };

        // 1. Loop-conditioned AdaLN modulation: 6 chunks of [B, 1, D]
        let cond_act = activation(ctx, &cond_2d, ActivationOp::Silu)?;
        let mods = self.ada_ln_proj.forward_infer_with_overlay(
            ctx,
            &cond_act,
            &join_param_path(prefix, "ada_ln_proj"),
            overlay,
        )?;
        let chunk = |i: usize| -> ComputeResult<DenseTensor> {
            let s = slice_dim(ctx, &mods, 1, i * d, (i + 1) * d)?;
            s.reshape(&[b as i64, 1, d as i64])
        };
        let shift_msa = chunk(0)?;
        let scale_msa = chunk(1)?;
        let gate_msa = activation(ctx, &chunk(2)?, ActivationOp::Tanh)?;
        let shift_mlp = chunk(3)?;
        let scale_mlp = chunk(4)?;
        let gate_mlp = activation(ctx, &chunk(5)?, ActivationOp::Tanh)?;

        // 2. AdaLN-RMSNorm + Self-Modulating Attention
        let w1 = overlay.resolve(
            ctx,
            &join_param_path(prefix, "norm1_weight"),
            &self.norm1_weight,
        )?;
        let h_mod1 = adaln_rmsnorm(ctx, hidden, &w1, &scale_msa, &shift_msa, self.cfg.norm_eps)?;
        let attn_raw = self.self_attn.forward_attention_with_overlay(
            ctx,
            &h_mod1,
            None,
            mask,
            position_ids,
            &join_param_path(prefix, "self_attn"),
            overlay,
        )?;
        let sm_logits = self.self_mod_gate.forward_infer_with_overlay(
            ctx,
            &h_mod1,
            &join_param_path(prefix, "self_mod_gate"),
            overlay,
        )?;
        let sm_gate = activation(ctx, &sm_logits, ActivationOp::Sigmoid)?;
        let attn_mod = mul(ctx, &attn_raw, &sm_gate)?;
        let h = gated_residual(ctx, hidden, &gate_msa, &attn_mod)?;

        // 3. AdaLN-RMSNorm + SwiGLU/GELU FFN
        let w2 = overlay.resolve(
            ctx,
            &join_param_path(prefix, "norm2_weight"),
            &self.norm2_weight,
        )?;
        let h_mod2 = adaln_rmsnorm(ctx, &h, &w2, &scale_mlp, &shift_mlp, self.cfg.norm_eps)?;
        let mlp_hidden = if let Some(ref w_gate) = self.mlp_gate {
            let g = w_gate.forward_infer_with_overlay(
                ctx,
                &h_mod2,
                &join_param_path(prefix, "mlp_gate"),
                overlay,
            )?;
            let u = self.mlp_up.forward_infer_with_overlay(
                ctx,
                &h_mod2,
                &join_param_path(prefix, "mlp_up"),
                overlay,
            )?;
            swiglu(ctx, &g, &u)?
        } else {
            let u = self.mlp_up.forward_infer_with_overlay(
                ctx,
                &h_mod2,
                &join_param_path(prefix, "mlp_up"),
                overlay,
            )?;
            activation(ctx, &u, ActivationOp::Gelu)?
        };
        let mlp_out = self.mlp_down.forward_infer_with_overlay(
            ctx,
            &mlp_hidden,
            &join_param_path(prefix, "mlp_down"),
            overlay,
        )?;
        gated_residual(ctx, &h, &gate_mlp, &mlp_out)
    }

    /// Runs `K = cond_per_loop.len()` shared-weight iterations on `x: [B, S, D]` and returns
    /// `(final_hidden, intermediate_loop_outputs)` where `intermediate_loop_outputs` has length `K`
    /// when `collect_deep_supervision == true` and is empty otherwise.
    pub fn forward_looped(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        cond_per_loop: &[DenseTensor],
        collect_deep_supervision: bool,
    ) -> ComputeResult<(DenseTensor, Vec<DenseTensor>)> {
        self.forward_looped_with_overlay(
            ctx,
            x,
            cond_per_loop,
            None,
            None,
            collect_deep_supervision,
            "",
            &NoopParamOverlay,
        )
    }

    /// Overlay-, mask-, and position-aware variant of [`LoopedDiTBlock::forward_looped`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_looped_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        cond_per_loop: &[DenseTensor],
        mask: Option<&DenseTensor>,
        position_ids: Option<&DenseTensor>,
        collect_deep_supervision: bool,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, Vec<DenseTensor>)> {
        if cond_per_loop.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "LoopedDiTBlock::forward_looped requires at least 1 loop conditioning tensor",
            ));
        }
        let mut h = x.clone();
        let mut intermediates = if collect_deep_supervision {
            Vec::with_capacity(cond_per_loop.len())
        } else {
            Vec::new()
        };
        for cond_k in cond_per_loop {
            h = self.forward_single_loop_with_overlay(
                ctx,
                &h,
                cond_k,
                mask,
                position_ids,
                prefix,
                overlay,
            )?;
            if collect_deep_supervision {
                intermediates.push(h.clone());
            }
        }
        Ok((h, intermediates))
    }
}

impl Module for LoopedDiTBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = vec![&self.norm1_weight, &self.norm2_weight];
        v.extend(self.ada_ln_proj.param_refs());
        v.extend(self.self_attn.param_refs());
        v.extend(self.self_mod_gate.param_refs());
        if let Some(ref g) = self.mlp_gate {
            v.extend(g.param_refs());
        }
        v.extend(self.mlp_up.param_refs());
        v.extend(self.mlp_down.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = vec![&mut self.norm1_weight, &mut self.norm2_weight];
        v.extend(self.ada_ln_proj.param_muts());
        v.extend(self.self_attn.param_muts());
        v.extend(self.self_mod_gate.param_muts());
        if let Some(ref mut g) = self.mlp_gate {
            v.extend(g.param_muts());
        }
        v.extend(self.mlp_up.param_muts());
        v.extend(self.mlp_down.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = vec![
            (join_param_path(prefix, "norm1_weight"), &self.norm1_weight),
            (join_param_path(prefix, "norm2_weight"), &self.norm2_weight),
        ];
        v.extend(
            self.ada_ln_proj
                .named_parameters(&join_param_path(prefix, "ada_ln_proj")),
        );
        v.extend(
            self.self_attn
                .named_parameters(&join_param_path(prefix, "self_attn")),
        );
        v.extend(
            self.self_mod_gate
                .named_parameters(&join_param_path(prefix, "self_mod_gate")),
        );
        if let Some(ref g) = self.mlp_gate {
            v.extend(g.named_parameters(&join_param_path(prefix, "mlp_gate")));
        }
        v.extend(
            self.mlp_up
                .named_parameters(&join_param_path(prefix, "mlp_up")),
        );
        v.extend(
            self.mlp_down
                .named_parameters(&join_param_path(prefix, "mlp_down")),
        );
        v
    }
}

// ============================================================================
// 3. DualLoopStateCarry (LoopMDM / dLoop / Don't Restart the Loop)
// ============================================================================

/// Bounded sigmoid-gated dual-axis latent state carry combining:
/// - **Horizontal carry** across outer denoising timesteps `t` (`h_prev_step_opt`)
/// - **Vertical carry** across inner recurrent depth loops `k` (`h_prev_loop_opt`)
///
/// Each active axis performs a convex sigmoid interpolation `acc + g * (prev - acc)` with
/// `g = sigmoid(W [norm(acc); norm(prev)] + b) in (0, 1)`, guaranteeing fixed-point preservation
/// and strict boundedness across arbitrarily deep `t x k` doubly iterative trajectories.
pub struct DualLoopStateCarry {
    pub d_model: usize,
    pub norm_eps: f32,
    pub cur_norm: RmsNorm,
    pub horiz_norm: RmsNorm,
    pub vert_norm: RmsNorm,
    pub horiz_gate_proj: Linear,
    pub vert_gate_proj: Linear,
}

impl DualLoopStateCarry {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        norm_eps: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 || !norm_eps.is_finite() || norm_eps < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "DualLoopStateCarry requires d_model > 0 and finite non-negative norm_eps",
            ));
        }
        let cur_norm = RmsNorm::new(ctx, d_model, norm_eps)?;
        let horiz_norm = RmsNorm::new(ctx, d_model, norm_eps)?;
        let vert_norm = RmsNorm::new(ctx, d_model, norm_eps)?;
        let horiz_gate_proj = Linear::new_with_bias(ctx, 2 * d_model, d_model, rng)?;
        let vert_gate_proj = Linear::new_with_bias(ctx, 2 * d_model, d_model, rng)?;
        Ok(Self {
            d_model,
            norm_eps,
            cur_norm,
            horiz_norm,
            vert_norm,
            horiz_gate_proj,
            vert_gate_proj,
        })
    }

    fn flatten_2d(&self, x: &DenseTensor, label: &'static str) -> ComputeResult<(DenseTensor, Vec<i64>)> {
        let rank = x.rank();
        let dims = x.dims();
        if (rank != 2 && rank != 3) || dims[rank - 1] != self.d_model {
            return Err(ComputeError::InvalidArgument(label));
        }
        let orig_shape: Vec<i64> = dims[..rank].iter().map(|&v| v as i64).collect();
        let rows = x.numel() / self.d_model;
        let flat = x.reshape(&[rows as i64, self.d_model as i64])?;
        Ok((flat, orig_shape))
    }

    #[allow(clippy::too_many_arguments)]
    fn blend_axis(
        &self,
        ctx: &ComputeContext,
        acc_2d: &DenseTensor,
        prev_2d: &DenseTensor,
        prev_norm: &RmsNorm,
        gate_proj: &Linear,
        prefix: &str,
        prev_norm_name: &str,
        gate_name: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let acc_n = self.cur_norm.forward_infer_with_overlay(
            ctx,
            acc_2d,
            &join_param_path(prefix, "cur_norm"),
            overlay,
        )?;
        let prev_n = prev_norm.forward_infer_with_overlay(
            ctx,
            prev_2d,
            &join_param_path(prefix, prev_norm_name),
            overlay,
        )?;
        let pair = cat_dim(ctx, &[&acc_n, &prev_n], 1)?;
        let logits = gate_proj.forward_infer_with_overlay(
            ctx,
            &pair,
            &join_param_path(prefix, gate_name),
            overlay,
        )?;
        let gate = activation(ctx, &logits, ActivationOp::Sigmoid)?;
        let diff = sub(ctx, prev_2d, acc_2d)?;
        let delta = mul(ctx, &gate, &diff)?;
        add(ctx, acc_2d, &delta)
    }

    /// Combines `h_cur` with optional horizontal (`h_prev_step_opt`) and vertical
    /// (`h_prev_loop_opt`) carried states. Supports 2D `[N, D]` and 3D `[B, S, D]` tensors.
    pub fn carry_step(
        &self,
        ctx: &ComputeContext,
        h_cur: &DenseTensor,
        h_prev_step_opt: Option<&DenseTensor>,
        h_prev_loop_opt: Option<&DenseTensor>,
    ) -> ComputeResult<DenseTensor> {
        self.carry_step_with_overlay(
            ctx,
            h_cur,
            h_prev_step_opt,
            h_prev_loop_opt,
            "",
            &NoopParamOverlay,
        )
    }

    /// Overlay-aware variant of [`DualLoopStateCarry::carry_step`].
    pub fn carry_step_with_overlay(
        &self,
        ctx: &ComputeContext,
        h_cur: &DenseTensor,
        h_prev_step_opt: Option<&DenseTensor>,
        h_prev_loop_opt: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let (mut acc, orig_shape) =
            self.flatten_2d(h_cur, "DualLoopStateCarry expects 2D [N, D] or 3D [B, S, D] h_cur")?;

        if let Some(h_prev_step) = h_prev_step_opt {
            let (prev_h, prev_shape) = self.flatten_2d(
                h_prev_step,
                "DualLoopStateCarry expects 2D/3D h_prev_step matching d_model",
            )?;
            if prev_shape != orig_shape {
                return Err(ComputeError::InvalidArgument(
                    "DualLoopStateCarry h_prev_step shape mismatch with h_cur",
                ));
            }
            acc = self.blend_axis(
                ctx,
                &acc,
                &prev_h,
                &self.horiz_norm,
                &self.horiz_gate_proj,
                prefix,
                "horiz_norm",
                "horiz_gate_proj",
                overlay,
            )?;
        }

        if let Some(h_prev_loop) = h_prev_loop_opt {
            let (prev_v, prev_shape) = self.flatten_2d(
                h_prev_loop,
                "DualLoopStateCarry expects 2D/3D h_prev_loop matching d_model",
            )?;
            if prev_shape != orig_shape {
                return Err(ComputeError::InvalidArgument(
                    "DualLoopStateCarry h_prev_loop shape mismatch with h_cur",
                ));
            }
            acc = self.blend_axis(
                ctx,
                &acc,
                &prev_v,
                &self.vert_norm,
                &self.vert_gate_proj,
                prefix,
                "vert_norm",
                "vert_gate_proj",
                overlay,
            )?;
        }

        acc.reshape(&orig_shape)
    }
}

impl Module for DualLoopStateCarry {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.cur_norm.param_refs();
        v.extend(self.horiz_norm.param_refs());
        v.extend(self.vert_norm.param_refs());
        v.extend(self.horiz_gate_proj.param_refs());
        v.extend(self.vert_gate_proj.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.cur_norm.param_muts();
        v.extend(self.horiz_norm.param_muts());
        v.extend(self.vert_norm.param_muts());
        v.extend(self.horiz_gate_proj.param_muts());
        v.extend(self.vert_gate_proj.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self
            .cur_norm
            .named_parameters(&join_param_path(prefix, "cur_norm"));
        v.extend(
            self.horiz_norm
                .named_parameters(&join_param_path(prefix, "horiz_norm")),
        );
        v.extend(
            self.vert_norm
                .named_parameters(&join_param_path(prefix, "vert_norm")),
        );
        v.extend(
            self.horiz_gate_proj
                .named_parameters(&join_param_path(prefix, "horiz_gate_proj")),
        );
        v.extend(
            self.vert_gate_proj
                .named_parameters(&join_param_path(prefix, "vert_gate_proj")),
        );
        v
    }
}

// ============================================================================
// 4. LatentCycleShiftSchedule (Mobius Seamless Looping Video via Latent Shift)
// ============================================================================

/// Circular frame-axis latent shift schedule for seamless looping video diffusion.
///
/// Shifting `[B, F, S, D]` latents cyclically across denoising steps eliminates start/end frame
/// seam artifacts while preserving exact invertibility (`unshift(shift(x, k), k) == x` bit-identically).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentCycleShiftSchedule {
    pub num_frames: usize,
    pub stride: usize,
}

impl LatentCycleShiftSchedule {
    pub fn new(num_frames: usize, stride: usize) -> ComputeResult<Self> {
        if num_frames == 0 {
            return Err(ComputeError::InvalidArgument(
                "LatentCycleShiftSchedule requires num_frames > 0",
            ));
        }
        Ok(Self { num_frames, stride })
    }

    /// Computes the cyclic frame shift offset for denoising step `step_idx` with frame count
    /// `num_frames` and per-step `stride`.
    #[inline]
    pub fn step_shift_offset(step_idx: usize, num_frames: usize, stride: usize) -> usize {
        if num_frames == 0 {
            return 0;
        }
        let s = (step_idx % num_frames) as u128;
        let st = (stride % num_frames) as u128;
        ((s * st) % (num_frames as u128)) as usize
    }

    /// Circularly shifts `video_latent: [B, F, S, D]` along frame axis `F` (`dim = 1`) such that
    /// `out[:, f, :, :] == video_latent[:, (f + shift_offset) % F, :, :]`.
    pub fn shift_frames(
        ctx: &ComputeContext,
        video_latent: &DenseTensor,
        shift_offset: usize,
    ) -> ComputeResult<DenseTensor> {
        if video_latent.rank() != 4 {
            return Err(ComputeError::InvalidArgument(
                "LatentCycleShiftSchedule::shift_frames expects 4D [B, F, S, D] tensor",
            ));
        }
        let f_len = video_latent.dims()[1];
        if f_len == 0 {
            return Err(ComputeError::InvalidArgument(
                "LatentCycleShiftSchedule::shift_frames requires frame dimension F > 0",
            ));
        }
        let k = (shift_offset % f_len) as isize;
        roll(ctx, video_latent, -k, 1)
    }

    /// Exact inverse of [`LatentCycleShiftSchedule::shift_frames`], restoring every element
    /// bit-for-bit (`unshift(shift(x, k), k) == x`).
    pub fn unshift_frames(
        ctx: &ComputeContext,
        shifted: &DenseTensor,
        shift_offset: usize,
    ) -> ComputeResult<DenseTensor> {
        if shifted.rank() != 4 {
            return Err(ComputeError::InvalidArgument(
                "LatentCycleShiftSchedule::unshift_frames expects 4D [B, F, S, D] tensor",
            ));
        }
        let f_len = shifted.dims()[1];
        if f_len == 0 {
            return Err(ComputeError::InvalidArgument(
                "LatentCycleShiftSchedule::unshift_frames requires frame dimension F > 0",
            ));
        }
        let k = (shift_offset % f_len) as isize;
        roll(ctx, shifted, k, 1)
    }

    /// Returns the cyclic shift offset for `step_idx` using this schedule's `(num_frames, stride)`.
    #[inline]
    pub fn offset_at(&self, step_idx: usize) -> usize {
        Self::step_shift_offset(step_idx, self.num_frames, self.stride)
    }

    /// Shifts `video_latent` by `self.offset_at(step_idx)`.
    pub fn shift_at_step(
        &self,
        ctx: &ComputeContext,
        video_latent: &DenseTensor,
        step_idx: usize,
    ) -> ComputeResult<DenseTensor> {
        Self::shift_frames(ctx, video_latent, self.offset_at(step_idx))
    }

    /// Unshifts `shifted` by `self.offset_at(step_idx)`.
    pub fn unshift_at_step(
        &self,
        ctx: &ComputeContext,
        shifted: &DenseTensor,
        step_idx: usize,
    ) -> ComputeResult<DenseTensor> {
        Self::unshift_frames(ctx, shifted, self.offset_at(step_idx))
    }
}

// ============================================================================
// 5. Intern-S2-Mobius Knowledge-Reasoning Decoupled Primitives
// ============================================================================

/// Globally shared knowledge memory repository of `num_experts` SwiGLU FFN experts with top-`k`
/// token routing, reusable across all reasoning stages and loops with zero parameter duplication.
pub struct SharedMemoryFfnPool {
    pub d_model: usize,
    pub d_ff: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub norm: RmsNorm,
    pub router: Linear,
    pub expert_bank: SwiGluExpertBank,
}

impl SharedMemoryFfnPool {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        d_ff: usize,
        num_experts: usize,
        top_k: usize,
        norm_eps: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 || d_ff == 0 || num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(ComputeError::InvalidArgument(
                "SharedMemoryFfnPool requires d_model > 0, d_ff > 0, and 1 <= top_k <= num_experts",
            ));
        }
        if !norm_eps.is_finite() || norm_eps < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "SharedMemoryFfnPool requires finite non-negative norm_eps",
            ));
        }
        let norm = RmsNorm::new(ctx, d_model, norm_eps)?;
        let router = Linear::new(ctx, d_model, num_experts, rng)?;
        let bank_seed = rng.next_u64();
        let expert_bank = SwiGluExpertBank::new(ctx, num_experts, d_model, d_ff, bank_seed)?;
        Ok(Self {
            d_model,
            d_ff,
            num_experts,
            top_k,
            norm,
            router,
            expert_bank,
        })
    }

    /// Queries the shared FFN knowledge pool for `hidden` (`[B, S, D]` or `[N, D]`).
    ///
    /// Returns `(memory_output, selected_expert_ids)` where `memory_output` matches `hidden`'s
    /// shape and `selected_expert_ids` has length `n_tokens * top_k` (token-major, each in
    /// `0..num_experts`).
    pub fn query_memory(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, Vec<usize>)> {
        self.query_memory_with_overlay(ctx, hidden, "", &NoopParamOverlay)
    }

    /// Overlay-aware variant of [`SharedMemoryFfnPool::query_memory`].
    pub fn query_memory_with_overlay(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, Vec<usize>)> {
        let rank = hidden.rank();
        let dims = hidden.dims();
        if (rank != 2 && rank != 3) || dims[rank - 1] != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "SharedMemoryFfnPool expects 2D [N, d_model] or 3D [B, S, d_model] hidden input",
            ));
        }
        let orig_shape: Vec<i64> = dims[..rank].iter().map(|&v| v as i64).collect();
        let n_tok = hidden.numel() / self.d_model;
        if n_tok == 0 {
            let empty = DenseTensor::zeros_f32(ctx, &orig_shape)?;
            return Ok((empty, Vec::new()));
        }

        let x_2d = hidden.reshape(&[n_tok as i64, self.d_model as i64])?;
        let x_norm = self.norm.forward_infer_with_overlay(
            ctx,
            &x_2d,
            &join_param_path(prefix, "norm"),
            overlay,
        )?;
        let logits_t = self.router.forward_infer_with_overlay(
            ctx,
            &x_norm,
            &join_param_path(prefix, "router"),
            overlay,
        )?;
        let logits = logits_t.to_f32_vec(ctx)?;

        let e_cnt = self.num_experts;
        let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e_cnt];
        let mut selected_expert_ids = Vec::with_capacity(n_tok * self.top_k);

        for t in 0..n_tok {
            let row = &logits[t * e_cnt..(t + 1) * e_cnt];
            let probs = synop_math::softmax_slice_f32(row);
            let mut scored: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top = &scored[..self.top_k];
            let sum_p: f32 = top.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
            for &(exp_id, p) in top {
                let w = p / sum_p;
                selected_expert_ids.push(exp_id);
                per_expert[exp_id].push((t, w));
            }
        }

        let total_assignments = n_tok * self.top_k;
        let mut packed_src_tokens = Vec::with_capacity(total_assignments);
        let mut packed_weights = Vec::with_capacity(total_assignments);
        let mut group_ends = Vec::with_capacity(e_cnt);
        for bucket in per_expert {
            for (tok, w) in bucket {
                packed_src_tokens.push(tok as i32);
                packed_weights.push(w);
            }
            group_ends.push(packed_src_tokens.len());
        }

        let src_t = i32_tensor_from_slice(ctx, &[packed_src_tokens.len() as i64], &packed_src_tokens)?;
        let w_t = DenseTensor::from_f32_slice(ctx, &[packed_weights.len() as i64], &packed_weights)?;
        let permuted = moe_topk_permute_fwd(ctx, &x_norm, &src_t)?;
        let expert_out = self.expert_bank.forward_grouped_with_overlay(
            ctx,
            &permuted,
            &group_ends,
            prefix,
            overlay,
        )?;
        let combined = moe_unpermute_combine_fwd(ctx, &expert_out, &src_t, &w_t, n_tok)?;
        let out = combined.reshape(&orig_shape)?;
        Ok((out, selected_expert_ids))
    }

    /// Aggregates per-expert routing counts from `selected_expert_ids`.
    pub fn expert_load_histogram(&self, selected_expert_ids: &[usize]) -> Vec<usize> {
        let mut counts = vec![0usize; self.num_experts];
        for &id in selected_expert_ids {
            if id < self.num_experts {
                counts[id] += 1;
            }
        }
        counts
    }
}

impl Module for SharedMemoryFfnPool {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.norm.param_refs();
        v.extend(self.router.param_refs());
        for exp in &self.expert_bank.experts {
            v.extend(exp.w_gate.param_refs());
            v.extend(exp.w_up.param_refs());
            v.extend(exp.w_down.param_refs());
        }
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.norm.param_muts();
        v.extend(self.router.param_muts());
        for exp in &mut self.expert_bank.experts {
            v.extend(exp.w_gate.param_muts());
            v.extend(exp.w_up.param_muts());
            v.extend(exp.w_down.param_muts());
        }
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self.norm.named_parameters(&join_param_path(prefix, "norm"));
        v.extend(
            self.router
                .named_parameters(&join_param_path(prefix, "router")),
        );
        for (i, exp) in self.expert_bank.experts.iter().enumerate() {
            let ep = join_param_path(prefix, &format!("experts.{i}"));
            v.extend(exp.w_gate.named_parameters(&join_param_path(&ep, "w_gate")));
            v.extend(exp.w_up.named_parameters(&join_param_path(&ep, "w_up")));
            v.extend(exp.w_down.named_parameters(&join_param_path(&ep, "w_down")));
        }
        v
    }
}

/// Compact ring/bank of shallow-and-deep hidden state carriers performing gated **Indirect Backward
/// Residual** fusion:
/// `h_out = h_cur + gate_bwd * proj(carrier_mix)`
///
/// Slot `0` preserves the shallow anchor representation once populated when `capacity >= 2`, while
/// slots `1..capacity` rotate through recent deeper states so later reasoning steps can revisit
/// shallow features and earlier loops can access global shared context.
pub struct MobiusBackwardResidual {
    pub d_model: usize,
    pub capacity: usize,
    pub norm_eps: f32,
    pub carrier_norm: RmsNorm,
    pub query_proj: Linear,
    pub carrier_proj: Linear,
    pub bwd_gate_proj: Linear,
    carriers: Vec<DenseTensor>,
    ring_cursor: usize,
}

impl MobiusBackwardResidual {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        capacity: usize,
        norm_eps: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_model == 0 || capacity == 0 || !norm_eps.is_finite() || norm_eps < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "MobiusBackwardResidual requires d_model > 0, capacity > 0, and finite norm_eps >= 0",
            ));
        }
        let carrier_norm = RmsNorm::new(ctx, d_model, norm_eps)?;
        let query_proj = Linear::new_with_bias(ctx, d_model, d_model, rng)?;
        let carrier_proj = Linear::new_with_bias(ctx, d_model, d_model, rng)?;
        let bwd_gate_proj = Linear::new_with_bias(ctx, 2 * d_model, d_model, rng)?;
        Ok(Self {
            d_model,
            capacity,
            norm_eps,
            carrier_norm,
            query_proj,
            carrier_proj,
            bwd_gate_proj,
            carriers: Vec::with_capacity(capacity),
            ring_cursor: if capacity > 1 { 1 } else { 0 },
        })
    }

    fn push_into_bank(
        carriers: &mut Vec<DenseTensor>,
        ring_cursor: &mut usize,
        capacity: usize,
        d_model: usize,
        state: DenseTensor,
    ) -> ComputeResult<()> {
        let rank = state.rank();
        if (rank != 2 && rank != 3) || state.dims()[rank - 1] != d_model {
            return Err(ComputeError::InvalidArgument(
                "MobiusBackwardResidual carrier must be 2D [N, d_model] or 3D [B, S, d_model]",
            ));
        }
        if carriers.len() < capacity {
            carriers.push(state);
        } else if capacity == 1 {
            carriers[0] = state;
        } else {
            let slot = (*ring_cursor).clamp(1, capacity - 1);
            carriers[slot] = state;
            *ring_cursor = if slot + 1 < capacity { slot + 1 } else { 1 };
        }
        Ok(())
    }

    /// Inserts a hidden state snapshot into the internal shallow-and-deep carrier bank.
    pub fn push_carrier(&mut self, state: DenseTensor) -> ComputeResult<()> {
        Self::push_into_bank(
            &mut self.carriers,
            &mut self.ring_cursor,
            self.capacity,
            self.d_model,
            state,
        )
    }

    /// Clears all stored hidden state carriers.
    pub fn clear_carriers(&mut self) {
        self.carriers.clear();
        self.ring_cursor = if self.capacity > 1 { 1 } else { 0 };
    }

    pub fn carrier_count(&self) -> usize {
        self.carriers.len()
    }

    pub fn carriers(&self) -> &[DenseTensor] {
        &self.carriers
    }

    /// Computes gated Indirect Backward Residual fusion using the internal carrier bank.
    pub fn fuse(&self, ctx: &ComputeContext, h_cur: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.fuse_with_carriers(ctx, h_cur, &self.carriers, "", &NoopParamOverlay)
    }

    /// Fuses `h_cur` with the internal carrier bank and appends the fused state into the bank.
    pub fn step_and_fuse(
        &mut self,
        ctx: &ComputeContext,
        h_cur: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let out = self.fuse(ctx, h_cur)?;
        self.push_carrier(out.clone())?;
        Ok(out)
    }

    /// Pure functional gated Indirect Backward Residual fusion against an explicit carrier slice:
    /// 1. Query-conditioned attention mix over `carriers`: `carrier_mix = sum_i softmax_i(<q, norm(c_i)>/sqrt(D)) * c_i`
    /// 2. Projection + sigmoid gate: `h_out = h_cur + sigmoid(W_g [h_cur; carrier_mix]) * W_p(carrier_mix)`
    pub fn fuse_with_carriers(
        &self,
        ctx: &ComputeContext,
        h_cur: &DenseTensor,
        carriers: &[DenseTensor],
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let rank = h_cur.rank();
        let dims = h_cur.dims();
        if (rank != 2 && rank != 3) || dims[rank - 1] != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "MobiusBackwardResidual expects 2D [N, d_model] or 3D [B, S, d_model] h_cur",
            ));
        }
        if carriers.is_empty() {
            return Ok(h_cur.clone());
        }
        let orig_shape: Vec<i64> = dims[..rank].iter().map(|&v| v as i64).collect();
        let n_tok = h_cur.numel() / self.d_model;
        let h_2d = h_cur.reshape(&[n_tok as i64, self.d_model as i64])?;

        let mut carriers_2d = Vec::with_capacity(carriers.len());
        for c in carriers {
            if c.rank() != rank || c.dims()[..rank] != dims[..rank] {
                return Err(ComputeError::InvalidArgument(
                    "MobiusBackwardResidual carrier shape mismatch with h_cur",
                ));
            }
            carriers_2d.push(c.reshape(&[n_tok as i64, self.d_model as i64])?);
        }

        // 1. Content-addressed soft attention across shallow & deep carriers
        let q = self.query_proj.forward_infer_with_overlay(
            ctx,
            &h_2d,
            &join_param_path(prefix, "query_proj"),
            overlay,
        )?;
        let inv_sqrt_d =
            DenseTensor::from_f32_slice(ctx, &[1, 1], &[1.0 / (self.d_model as f32).sqrt()])?;
        let mut score_cols = Vec::with_capacity(carriers_2d.len());
        for c_2d in &carriers_2d {
            let c_norm = self.carrier_norm.forward_infer_with_overlay(
                ctx,
                c_2d,
                &join_param_path(prefix, "carrier_norm"),
                overlay,
            )?;
            let qk = mul(ctx, &q, &c_norm)?;
            let dot = sum_dim(ctx, &qk, 1, true)?;
            let scaled = binary_broadcast(ctx, &dot, &inv_sqrt_d, BinaryBroadcastOp::Mul)?;
            score_cols.push(scaled);
        }
        let score_refs: Vec<&DenseTensor> = score_cols.iter().collect();
        let scores = cat_dim(ctx, &score_refs, 1)?;
        let weights = softmax(ctx, &scores)?;

        let mut carrier_mix =
            DenseTensor::zeros_f32(ctx, &[n_tok as i64, self.d_model as i64])?;
        for (i, c_2d) in carriers_2d.iter().enumerate() {
            let w_i = slice_dim(ctx, &weights, 1, i, i + 1)?;
            let weighted = binary_broadcast(ctx, c_2d, &w_i, BinaryBroadcastOp::Mul)?;
            carrier_mix = add(ctx, &carrier_mix, &weighted)?;
        }

        // 2. Indirect Backward Residual: h_out = h_cur + gate_bwd * proj(carrier_mix)
        let proj = self.carrier_proj.forward_infer_with_overlay(
            ctx,
            &carrier_mix,
            &join_param_path(prefix, "carrier_proj"),
            overlay,
        )?;
        let gate_in = cat_dim(ctx, &[&h_2d, &carrier_mix], 1)?;
        let gate_logits = self.bwd_gate_proj.forward_infer_with_overlay(
            ctx,
            &gate_in,
            &join_param_path(prefix, "bwd_gate_proj"),
            overlay,
        )?;
        let gate_bwd = activation(ctx, &gate_logits, ActivationOp::Sigmoid)?;
        let delta = mul(ctx, &gate_bwd, &proj)?;
        let out_2d = add(ctx, &h_2d, &delta)?;
        out_2d.reshape(&orig_shape)
    }
}

impl Module for MobiusBackwardResidual {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.carrier_norm.param_refs();
        v.extend(self.query_proj.param_refs());
        v.extend(self.carrier_proj.param_refs());
        v.extend(self.bwd_gate_proj.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.carrier_norm.param_muts();
        v.extend(self.query_proj.param_muts());
        v.extend(self.carrier_proj.param_muts());
        v.extend(self.bwd_gate_proj.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self
            .carrier_norm
            .named_parameters(&join_param_path(prefix, "carrier_norm"));
        v.extend(
            self.query_proj
                .named_parameters(&join_param_path(prefix, "query_proj")),
        );
        v.extend(
            self.carrier_proj
                .named_parameters(&join_param_path(prefix, "carrier_proj")),
        );
        v.extend(
            self.bwd_gate_proj
                .named_parameters(&join_param_path(prefix, "bwd_gate_proj")),
        );
        v
    }
}

/// Independent Self-Attention Reasoner stage inside [`MobiusDecoupledBlock`].
pub struct MobiusAttentionReasoner {
    pub norm: RmsNorm,
    pub self_attn: UniversalAttention,
}

impl MobiusAttentionReasoner {
    pub fn new(
        ctx: &ComputeContext,
        attn_cfg: &UniversalAttentionConfig,
        norm_eps: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let norm = RmsNorm::new(ctx, attn_cfg.d_model, norm_eps)?;
        let self_attn = UniversalAttention::new_gqa(ctx, attn_cfg, rng)?;
        Ok(Self { norm, self_attn })
    }

    pub fn forward_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        mask: Option<&DenseTensor>,
        position_ids: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let (b, s, dim) = (d[0], d[1], d[2]);
        let flat = x.reshape(&[(b * s) as i64, dim as i64])?;
        let normed = self
            .norm
            .forward_infer_with_overlay(ctx, &flat, &join_param_path(prefix, "norm"), overlay)?
            .reshape(&[b as i64, s as i64, dim as i64])?;
        let attn = self.self_attn.forward_attention_with_overlay(
            ctx,
            &normed,
            None,
            mask,
            position_ids,
            &join_param_path(prefix, "self_attn"),
            overlay,
        )?;
        add(ctx, x, &attn)
    }
}

impl Module for MobiusAttentionReasoner {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.norm.param_refs();
        v.extend(self.self_attn.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.norm.param_muts();
        v.extend(self.self_attn.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self.norm.named_parameters(&join_param_path(prefix, "norm"));
        v.extend(
            self.self_attn
                .named_parameters(&join_param_path(prefix, "self_attn")),
        );
        v
    }
}

/// Configuration for [`MobiusDecoupledBlock`].
#[derive(Clone, Copy, Debug)]
pub struct MobiusDecoupledConfig {
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// Number of independent Self-Attention Reasoners `M` sharing the single FFN memory pool.
    pub num_reasoners: usize,
    /// Number of FFN experts in the single shared [`SharedMemoryFfnPool`].
    pub num_memory_experts: usize,
    /// Active top-`k` memory experts queried per reasoning step.
    pub memory_top_k: usize,
    /// Capacity of the [`MobiusBackwardResidual`] carrier bank.
    pub carrier_capacity: usize,
    pub qk_norm: bool,
    pub mask_mode: AttentionMaskMode,
    pub pos_encoding: PositionEncodingKind,
    pub norm_eps: f32,
}

impl MobiusDecoupledConfig {
    pub fn standard(
        d_model: usize,
        d_ff: usize,
        n_heads: usize,
        num_reasoners: usize,
        num_memory_experts: usize,
        memory_top_k: usize,
    ) -> Self {
        Self {
            d_model,
            d_ff,
            n_heads,
            n_kv_heads: n_heads,
            num_reasoners,
            num_memory_experts,
            memory_top_k,
            carrier_capacity: num_reasoners.max(2) + 1,
            qk_norm: true,
            mask_mode: AttentionMaskMode::Bidirectional,
            pos_encoding: PositionEncodingKind::None,
            norm_eps: 1e-6,
        }
    }
}

/// Telemetry and intermediate latent state output of [`MobiusDecoupledBlock::forward_reasoning`].
pub struct MobiusReasoningOutput {
    /// Final refined hidden state `[B, S, D]`.
    pub hidden: DenseTensor,
    /// Hidden state snapshot after each outer reasoning loop `0..num_loops`.
    pub loop_states: Vec<DenseTensor>,
    /// Selected shared-memory expert IDs for each `(loop_idx, reasoner_idx)` invocation.
    pub expert_routing_history: Vec<Vec<usize>>,
    /// Final compact carrier bank snapshots retained by [`MobiusBackwardResidual`].
    pub carrier_snapshots: Vec<DenseTensor>,
}

/// Knowledge-Reasoning Decoupled block (`Intern-S2-Mobius` / `Mobius-v0`) coupling `M`
/// independent Self-Attention Reasoners with ONE globally shared [`SharedMemoryFfnPool`] and a
/// [`MobiusBackwardResidual`] indirect backward carrier bridge.
pub struct MobiusDecoupledBlock {
    pub cfg: MobiusDecoupledConfig,
    /// `M` independent Self-Attention Reasoners.
    pub reasoners: Vec<MobiusAttentionReasoner>,
    /// Single globally shared FFN knowledge repository (zero parameter duplication across reasoners).
    pub shared_memory: Arc<SharedMemoryFfnPool>,
    /// Gated Indirect Backward Residual carrier bridge.
    pub backward_residual: MobiusBackwardResidual,
}

impl MobiusDecoupledBlock {
    /// Constructs a [`MobiusDecoupledBlock`] owning a freshly initialized single
    /// [`SharedMemoryFfnPool`] shared across all `cfg.num_reasoners` reasoners.
    pub fn new(
        ctx: &ComputeContext,
        cfg: MobiusDecoupledConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let pool = Arc::new(SharedMemoryFfnPool::new(
            ctx,
            cfg.d_model,
            cfg.d_ff,
            cfg.num_memory_experts,
            cfg.memory_top_k,
            cfg.norm_eps,
            rng,
        )?);
        Self::with_shared_memory(ctx, cfg, pool, rng)
    }

    /// Constructs a [`MobiusDecoupledBlock`] wired to an externally owned global
    /// `Arc<SharedMemoryFfnPool>`, enabling multi-block knowledge sharing with zero duplication.
    pub fn with_shared_memory(
        ctx: &ComputeContext,
        cfg: MobiusDecoupledConfig,
        shared_memory: Arc<SharedMemoryFfnPool>,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0
            || cfg.n_heads == 0
            || cfg.n_kv_heads == 0
            || cfg.num_reasoners == 0
            || cfg.carrier_capacity == 0
        {
            return Err(ComputeError::InvalidArgument(
                "MobiusDecoupledBlock requires non-zero d_model, n_heads, n_kv_heads, num_reasoners, carrier_capacity",
            ));
        }
        if cfg.d_model % cfg.n_heads != 0 || cfg.n_heads % cfg.n_kv_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "MobiusDecoupledBlock requires d_model % n_heads == 0 and n_heads % n_kv_heads == 0",
            ));
        }
        if shared_memory.d_model != cfg.d_model {
            return Err(ComputeError::InvalidArgument(
                "MobiusDecoupledBlock shared_memory d_model mismatch",
            ));
        }

        let attn_cfg = UniversalAttentionConfig {
            d_model: cfg.d_model,
            kv_in_dim: cfg.d_model,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.d_model / cfg.n_heads,
            mask_mode: cfg.mask_mode,
            pos_encoding: cfg.pos_encoding,
            qk_norm: cfg.qk_norm,
            qk_norm_eps: cfg.norm_eps,
            logit_softcap: None,
            use_bias: true,
        };

        let mut reasoners = Vec::with_capacity(cfg.num_reasoners);
        for _ in 0..cfg.num_reasoners {
            reasoners.push(MobiusAttentionReasoner::new(
                ctx,
                &attn_cfg,
                cfg.norm_eps,
                rng,
            )?);
        }
        let backward_residual =
            MobiusBackwardResidual::new(ctx, cfg.d_model, cfg.carrier_capacity, cfg.norm_eps, rng)?;

        Ok(Self {
            cfg,
            reasoners,
            shared_memory,
            backward_residual,
        })
    }

    pub fn shared_memory(&self) -> &Arc<SharedMemoryFfnPool> {
        &self.shared_memory
    }

    pub fn num_reasoners(&self) -> usize {
        self.reasoners.len()
    }

    /// Executes `num_loops` dynamic latent reasoning cycles where each of the `M` independent
    /// attention reasoners queries the single shared FFN pool and fuses shallow-and-deep carriers
    /// via [`MobiusBackwardResidual`].
    pub fn forward_reasoning(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        num_loops: usize,
        mask: Option<&DenseTensor>,
        position_ids: Option<&DenseTensor>,
    ) -> ComputeResult<MobiusReasoningOutput> {
        self.forward_reasoning_with_overlay(
            ctx,
            x,
            num_loops,
            mask,
            position_ids,
            "",
            &NoopParamOverlay,
        )
    }

    /// Overlay-aware variant of [`MobiusDecoupledBlock::forward_reasoning`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_reasoning_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        num_loops: usize,
        mask: Option<&DenseTensor>,
        position_ids: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<MobiusReasoningOutput> {
        if x.rank() != 3 || x.dims()[2] != self.cfg.d_model {
            return Err(ComputeError::InvalidArgument(
                "MobiusDecoupledBlock expects 3D [B, S, d_model] input",
            ));
        }
        if num_loops == 0 {
            return Err(ComputeError::InvalidArgument(
                "MobiusDecoupledBlock requires num_loops >= 1",
            ));
        }

        let mut h = x.clone();
        let mut carriers: Vec<DenseTensor> = Vec::with_capacity(self.cfg.carrier_capacity);
        let mut ring_cursor = if self.cfg.carrier_capacity > 1 { 1 } else { 0 };
        // Seed shallow anchor at slot 0.
        MobiusBackwardResidual::push_into_bank(
            &mut carriers,
            &mut ring_cursor,
            self.cfg.carrier_capacity,
            self.cfg.d_model,
            x.clone(),
        )?;

        let mut loop_states = Vec::with_capacity(num_loops);
        let mut expert_routing_history = Vec::with_capacity(num_loops * self.reasoners.len());
        let mem_prefix = join_param_path(prefix, "shared_memory");
        let bwd_prefix = join_param_path(prefix, "backward_residual");

        for _loop_idx in 0..num_loops {
            for (r_idx, reasoner) in self.reasoners.iter().enumerate() {
                // 1. Independent Self-Attention Reasoning
                let r_prefix = join_param_path(prefix, &format!("reasoners.{r_idx}"));
                h = reasoner.forward_with_overlay(ctx, &h, mask, position_ids, &r_prefix, overlay)?;

                // 2. Query the single globally shared FFN knowledge memory pool
                let (mem_out, expert_ids) =
                    self.shared_memory
                        .query_memory_with_overlay(ctx, &h, &mem_prefix, overlay)?;
                h = add(ctx, &h, &mem_out)?;
                expert_routing_history.push(expert_ids);

                // 3. Indirect Backward Residual fusion with shallow anchor + deep carriers
                h = self.backward_residual.fuse_with_carriers(
                    ctx,
                    &h,
                    &carriers,
                    &bwd_prefix,
                    overlay,
                )?;
                MobiusBackwardResidual::push_into_bank(
                    &mut carriers,
                    &mut ring_cursor,
                    self.cfg.carrier_capacity,
                    self.cfg.d_model,
                    h.clone(),
                )?;
            }
            loop_states.push(h.clone());
        }

        Ok(MobiusReasoningOutput {
            hidden: h,
            loop_states,
            expert_routing_history,
            carrier_snapshots: carriers,
        })
    }
}

impl Module for MobiusDecoupledBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = Vec::new();
        for r in &self.reasoners {
            v.extend(r.param_refs());
        }
        v.extend(self.shared_memory.param_refs());
        v.extend(self.backward_residual.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = Vec::new();
        for r in &mut self.reasoners {
            v.extend(r.param_muts());
        }
        if let Some(pool) = Arc::get_mut(&mut self.shared_memory) {
            v.extend(pool.param_muts());
        }
        v.extend(self.backward_residual.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = Vec::new();
        for (i, r) in self.reasoners.iter().enumerate() {
            v.extend(r.named_parameters(&join_param_path(prefix, &format!("reasoners.{i}"))));
        }
        v.extend(
            self.shared_memory
                .named_parameters(&join_param_path(prefix, "shared_memory")),
        );
        v.extend(
            self.backward_residual
                .named_parameters(&join_param_path(prefix, "backward_residual")),
        );
        v
    }
}

// ============================================================================
// 6. RtcChunkStitcher (Physical Intelligence Real-Time Chunking [RTC])
// ============================================================================

/// Physical Intelligence Real-Time Chunking (RTC) action chunk stitcher and training-time prefix
/// mask builder.
#[derive(Clone, Copy, Debug, Default)]
pub struct RtcChunkStitcher;

impl RtcChunkStitcher {
    /// Computes per-timestep previous-chunk blend weights `w_prev[t] in [0, 1]` over `0..horizon`:
    /// - `0..committed_prefix_len`: `1.0` (hard committed prefix)
    /// - `committed_prefix_len..(committed_prefix_len + delay_steps).min(horizon)`: strictly
    ///   decreasing normalized exponential soft-mask bridging smoothly from `1.0` to `0.0`
    /// - remainder: `0.0` (fresh proposed chunk)
    pub fn soft_mask_weights(
        horizon: usize,
        committed_prefix_len: usize,
        delay_steps: usize,
        soft_mask_decay: f32,
    ) -> ComputeResult<Vec<f32>> {
        if horizon == 0 {
            return Err(ComputeError::InvalidArgument(
                "RtcChunkStitcher requires horizon > 0",
            ));
        }
        if committed_prefix_len > horizon {
            return Err(ComputeError::InvalidArgument(
                "RtcChunkStitcher requires committed_prefix_len <= horizon",
            ));
        }
        if !soft_mask_decay.is_finite() || soft_mask_decay <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "RtcChunkStitcher requires finite soft_mask_decay > 0",
            ));
        }

        let mut weights = vec![0.0f32; horizon];
        for w in weights.iter_mut().take(committed_prefix_len) {
            *w = 1.0;
        }
        let transition_end = committed_prefix_len.saturating_add(delay_steps).min(horizon);
        let window_len = transition_end.saturating_sub(committed_prefix_len);
        if window_len > 0 {
            let exp_end = (-soft_mask_decay).exp();
            let denom = 1.0 - exp_end;
            for k in 0..window_len {
                let u = (k + 1) as f32 / (window_len + 1) as f32;
                let w = if denom > 1e-6 {
                    ((-soft_mask_decay * u).exp() - exp_end) / denom
                } else {
                    1.0 - u
                };
                weights[committed_prefix_len + k] = w.clamp(0.0, 1.0);
            }
        }
        Ok(weights)
    }

    /// Stitches an asynchronous `proposed_chunk` onto the active `prev_chunk` (both flattened
    /// `[horizon, action_dim]`):
    /// - Steps `0..committed_prefix_len` are copied **bit-identically** from `prev_chunk`
    /// - Steps `committed_prefix_len..(committed_prefix_len + delay_steps).min(horizon)` apply
    ///   exponential soft-mask blending `w * prev + (1 - w) * proposed`
    /// - Remaining steps are copied **bit-identically** from `proposed_chunk`
    pub fn blend_prefix_inpaint(
        prev_chunk: &[f32],
        proposed_chunk: &[f32],
        horizon: usize,
        action_dim: usize,
        committed_prefix_len: usize,
        delay_steps: usize,
        soft_mask_decay: f32,
    ) -> ComputeResult<Vec<f32>> {
        if horizon == 0 || action_dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "RtcChunkStitcher::blend_prefix_inpaint requires horizon > 0 and action_dim > 0",
            ));
        }
        let expected_len = horizon
            .checked_mul(action_dim)
            .ok_or(ComputeError::InvalidArgument(
                "RtcChunkStitcher horizon * action_dim overflow",
            ))?;
        if prev_chunk.len() != expected_len || proposed_chunk.len() != expected_len {
            return Err(ComputeError::InvalidArgument(
                "RtcChunkStitcher prev_chunk and proposed_chunk must have length horizon * action_dim",
            ));
        }
        if prev_chunk.iter().any(|v| !v.is_finite())
            || proposed_chunk.iter().any(|v| !v.is_finite())
        {
            return Err(ComputeError::InvalidArgument(
                "RtcChunkStitcher requires all chunk action values to be finite",
            ));
        }

        let weights =
            Self::soft_mask_weights(horizon, committed_prefix_len, delay_steps, soft_mask_decay)?;
        let transition_end = committed_prefix_len.saturating_add(delay_steps).min(horizon);
        let mut out = vec![0.0f32; expected_len];

        for (t, &w_prev) in weights.iter().enumerate() {
            let row_start = t * action_dim;
            let row_end = row_start + action_dim;
            if t < committed_prefix_len {
                // Bit-identical preservation of committed prefix.
                out[row_start..row_end].copy_from_slice(&prev_chunk[row_start..row_end]);
            } else if t < transition_end {
                let w_new = 1.0 - w_prev;
                for a in 0..action_dim {
                    let idx = row_start + a;
                    out[idx] = w_prev * prev_chunk[idx] + w_new * proposed_chunk[idx];
                }
            } else {
                // Clean copy of fresh suffix steps.
                out[row_start..row_end].copy_from_slice(&proposed_chunk[row_start..row_end]);
            }
        }
        Ok(out)
    }

    /// Builds a Training-Time RTC binary conditioning prefix mask of length `horizon`:
    /// `1.0` on frozen prefix `0..simulated_delay.min(horizon)` and `0.0` on the predicted suffix.
    pub fn build_rtc_training_prefix_mask(horizon: usize, simulated_delay: usize) -> Vec<f32> {
        let clamped_delay = simulated_delay.min(horizon);
        let mut mask = vec![0.0f32; horizon];
        for v in mask.iter_mut().take(clamped_delay) {
            *v = 1.0;
        }
        mask
    }
}

// ============================================================================
// 7. FeatureCacheForecaster Trait & TaylorSeerForecaster
// ============================================================================

/// Dyn-compatible L3 trait for zero-training diffusion / Looped-DiT intermediate feature cache
/// forecasting.
pub trait FeatureCacheForecaster: Send + Sync {
    fn name(&self) -> &'static str;
    fn order(&self) -> usize;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn reset(&mut self);
    /// Records an exact computed feature tensor at scalar step/timestep coordinate `t`.
    fn observe(&mut self, t: f32, feature: DenseTensor) -> ComputeResult<()>;
    /// Forecasts the feature tensor at `target_t` from previously observed history.
    fn forecast(&self, ctx: &ComputeContext, target_t: f32) -> ComputeResult<DenseTensor>;
}

const _: Option<&dyn FeatureCacheForecaster> = None;

/// `k`-th order (`1..=3`) Newton divided-difference feature cache forecaster (`TaylorSeer`) for
/// zero-training DiT / Looped-DiT denoising step acceleration.
///
/// Computes exact `f64` Newton divided-difference interpolation/extrapolation weights over the
/// most recent `min(order + 1, history.len())` distinct observations and applies them as a
/// device-resident linear combination of cached [`DenseTensor`]s.
pub struct TaylorSeerForecaster {
    order: usize,
    history: Vec<(f32, DenseTensor)>,
    expected_shape: Option<Vec<usize>>,
}

impl TaylorSeerForecaster {
    /// Creates a `TaylorSeerForecaster` of polynomial order `order` (`1..=3`).
    pub fn new(order: usize) -> ComputeResult<Self> {
        if !(1..=3).contains(&order) {
            return Err(ComputeError::InvalidArgument(
                "TaylorSeerForecaster requires order in 1..=3",
            ));
        }
        Ok(Self {
            order,
            history: Vec::with_capacity(order + 1),
            expected_shape: None,
        })
    }

    /// Computes exact `f64` Newton divided-difference basis weights `[w_0, ..., w_p]` for the active
    /// history nodes evaluated at `target_t`, such that `P(target_t) = sum_i w_i * F(t_i)`.
    pub fn newton_weights(&self, target_t: f32) -> ComputeResult<Vec<f64>> {
        if !target_t.is_finite() {
            return Err(ComputeError::InvalidArgument(
                "TaylorSeerForecaster requires finite target_t",
            ));
        }
        if self.history.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "TaylorSeerForecaster::forecast called with empty observation history",
            ));
        }
        let n = self.history.len().min(self.order + 1);
        let start = self.history.len() - n;
        let xs: Vec<f64> = self.history[start..].iter().map(|(t, _)| *t as f64).collect();
        let t_q = target_t as f64;

        let mut weights = vec![0.0f64; n];
        let mut dd = vec![0.0f64; n];
        for (basis_idx, w_slot) in weights.iter_mut().enumerate() {
            // Evaluate Newton divided-difference table on unit basis vector e_{basis_idx}.
            for (i, d) in dd.iter_mut().enumerate() {
                *d = if i == basis_idx { 1.0 } else { 0.0 };
            }
            for j in 1..n {
                for i in (j..n).rev() {
                    let denom = xs[i] - xs[i - j];
                    if denom.abs() < 1e-12 {
                        return Err(ComputeError::InvalidArgument(
                            "TaylorSeerForecaster encountered duplicate/indistinguishable timesteps",
                        ));
                    }
                    dd[i] = (dd[i] - dd[i - 1]) / denom;
                }
            }
            // Horner evaluation of the Newton polynomial at t_q.
            let mut val = dd[n - 1];
            for j in (0..n - 1).rev() {
                val = val * (t_q - xs[j]) + dd[j];
            }
            *w_slot = val;
        }
        Ok(weights)
    }
}

impl FeatureCacheForecaster for TaylorSeerForecaster {
    fn name(&self) -> &'static str {
        "taylor_seer_forecaster"
    }

    fn order(&self) -> usize {
        self.order
    }

    fn len(&self) -> usize {
        self.history.len()
    }

    fn reset(&mut self) {
        self.history.clear();
        self.expected_shape = None;
    }

    fn observe(&mut self, t: f32, feature: DenseTensor) -> ComputeResult<()> {
        if !t.is_finite() {
            return Err(ComputeError::InvalidArgument(
                "TaylorSeerForecaster::observe requires finite timestep t",
            ));
        }
        let shape: Vec<usize> = feature.dims()[..feature.rank()].to_vec();
        if let Some(ref exp) = self.expected_shape {
            if exp != &shape {
                return Err(ComputeError::InvalidArgument(
                    "TaylorSeerForecaster::observe tensor shape mismatch",
                ));
            }
        } else {
            self.expected_shape = Some(shape);
        }

        // Replace an existing entry at the same coordinate to keep abscissae strictly distinct.
        if let Some(pos) = self
            .history
            .iter()
            .position(|(prev_t, _)| ((*prev_t as f64) - (t as f64)).abs() < 1e-9)
        {
            self.history.remove(pos);
        }
        self.history.push((t, feature));
        let max_keep = self.order + 1;
        if self.history.len() > max_keep {
            let excess = self.history.len() - max_keep;
            self.history.drain(0..excess);
        }
        Ok(())
    }

    fn forecast(&self, ctx: &ComputeContext, target_t: f32) -> ComputeResult<DenseTensor> {
        let weights = self.newton_weights(target_t)?;
        let n = weights.len();
        let start = self.history.len() - n;

        let mut acc: Option<DenseTensor> = None;
        for (i, &w) in weights.iter().enumerate() {
            let feat = &self.history[start + i].1;
            let w_t = DenseTensor::from_f32_slice(ctx, &[1], &[w as f32])?;
            let term = binary_broadcast(ctx, feat, &w_t, BinaryBroadcastOp::Mul)?;
            acc = Some(match acc {
                None => term,
                Some(prev) => add(ctx, &prev, &term)?,
            });
        }
        acc.ok_or(ComputeError::InvalidArgument(
            "TaylorSeerForecaster::forecast has no cached history",
        ))
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn all_finite(vals: &[f32]) -> bool {
        vals.iter().all(|v| v.is_finite())
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn flow_map_conditioner_shapes_and_formulation_validation() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut rng = SplitMix64::new(101);
        let cond = FlowMapConditioner::new(&ctx, 16, 24, &mut rng).unwrap();

        // MeanFlow valid: 0 <= r <= t <= 1
        let mf = TransportFormulation::MeanFlow { r_t_ratio: 0.5 };
        let t = [0.2f32, 0.6, 1.0];
        let r = [0.0f32, 0.3, 0.8];
        let out_mf = cond.forward(&ctx, &t, &r, &mf).unwrap();
        assert_eq!(&out_mf.dims()[..2], &[3, 24]);
        let mf_vals = out_mf.to_f32_vec(&ctx).unwrap();
        assert!(all_finite(&mf_vals));

        // MeanFlow invalid: r > t rejected
        assert!(cond.forward(&ctx, &[0.4], &[0.6], &mf).is_err());
        // MeanFlow invalid: t > 1 or r < 0 or NaN rejected
        assert!(cond.forward(&ctx, &[1.2], &[0.5], &mf).is_err());
        assert!(cond.forward(&ctx, &[0.5], &[-0.1], &mf).is_err());
        assert!(cond.forward(&ctx, &[f32::NAN], &[0.1], &mf).is_err());

        // Shortcut valid: d > 0
        let sc = TransportFormulation::ShortcutFlow { step_size_d: 0.125 };
        let out_sc = cond
            .forward(&ctx, &[0.25, 0.75], &[0.125, 0.25], &sc)
            .unwrap();
        assert_eq!(&out_sc.dims()[..2], &[2, 24]);
        assert!(all_finite(&out_sc.to_f32_vec(&ctx).unwrap()));
        // Shortcut invalid: d <= 0 rejected
        assert!(cond.forward(&ctx, &[0.5], &[0.0], &sc).is_err());
        assert!(cond.forward(&ctx, &[0.5], &[-0.25], &sc).is_err());
        assert!(cond
            .forward(
                &ctx,
                &[0.5],
                &[0.1],
                &TransportFormulation::ShortcutFlow { step_size_d: 0.0 }
            )
            .is_err());

        // DiffusionForcing & FlowSdeExploration & RectifiedFlow
        let df = TransportFormulation::DiffusionForcing {
            per_frame_t: vec![0.1, 0.4, 0.9],
        };
        let sec_df = FlowMapConditioner::derive_secondary_channel(&[0.2, 0.8], &df).unwrap();
        let out_df = cond.forward(&ctx, &[0.2, 0.8], &sec_df, &df).unwrap();
        assert_eq!(&out_df.dims()[..2], &[2, 24]);
        assert!(all_finite(&out_df.to_f32_vec(&ctx).unwrap()));

        let sde = TransportFormulation::FlowSdeExploration { sigma_scale: 0.2 };
        let out_sde = cond.forward(&ctx, &[0.5], &[0.2], &sde).unwrap();
        assert_eq!(&out_sde.dims()[..2], &[1, 24]);
        assert!(cond.forward(&ctx, &[0.5], &[-0.1], &sde).is_err());

        let rf = TransportFormulation::RectifiedFlow;
        let out_rf = cond.forward(&ctx, &[0.5], &[0.0], &rf).unwrap();
        assert_eq!(&out_rf.dims()[..2], &[1, 24]);
    }

    #[test]
    fn looped_dit_block_deep_supervision_k3_finite_and_evolving() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut rng = SplitMix64::new(202);
        let cfg = LoopedDiTConfig::standard(16, 12, 4, 32);
        let blk = LoopedDiTBlock::new(&ctx, cfg, &mut rng).unwrap();

        let (b, s, d) = (2usize, 5, 16);
        let x_data: Vec<f32> = (0..b * s * d)
            .map(|i| ((i as f32) * 0.17).sin() * 0.8)
            .collect();
        let x = DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &x_data).unwrap();

        let cond_mod = FlowMapConditioner::new(&ctx, 8, 12, &mut rng).unwrap();
        let mf = TransportFormulation::MeanFlow { r_t_ratio: 0.5 };
        let c0 = cond_mod.forward(&ctx, &[0.9, 0.8], &[0.45, 0.4], &mf).unwrap();
        let c1 = cond_mod.forward(&ctx, &[0.6, 0.5], &[0.3, 0.25], &mf).unwrap();
        let c2 = cond_mod.forward(&ctx, &[0.3, 0.2], &[0.15, 0.1], &mf).unwrap();

        let (final_h, intermediates) = blk.forward_looped(&ctx, &x, &[c0, c1, c2], true).unwrap();
        assert_eq!(&final_h.dims()[..3], &[b, s, d]);
        assert_eq!(intermediates.len(), 3);

        let v0 = intermediates[0].to_f32_vec(&ctx).unwrap();
        let v1 = intermediates[1].to_f32_vec(&ctx).unwrap();
        let v2 = intermediates[2].to_f32_vec(&ctx).unwrap();
        let vf = final_h.to_f32_vec(&ctx).unwrap();

        assert!(all_finite(&v0) && all_finite(&v1) && all_finite(&v2) && all_finite(&vf));
        // Final output equals last deep-supervision state
        assert_eq!(max_abs_diff(&vf, &v2), 0.0);
        // State genuinely evolves across K = 3 loops (no collapse to identity or stagnation)
        assert!(max_abs_diff(&x_data, &v0) > 1e-4, "loop 0 did not transform input");
        assert!(max_abs_diff(&v0, &v1) > 1e-4, "loop 1 did not evolve beyond loop 0");
        assert!(max_abs_diff(&v1, &v2) > 1e-4, "loop 2 did not evolve beyond loop 1");

        // Verify collect_deep_supervision = false returns empty vec and matching final output
        let c_single = cond_mod.forward(&ctx, &[0.5, 0.5], &[0.25, 0.25], &mf).unwrap();
        let (_, empty_ds) = blk
            .forward_looped(&ctx, &x, core::slice::from_ref(&c_single), false)
            .unwrap();
        assert!(empty_ds.is_empty());

        // Verify GELU FFN variant + zero_init_adaln exact identity
        let mut cfg_gelu = cfg;
        cfg_gelu.use_swiglu = false;
        let mut blk_gelu = LoopedDiTBlock::new(&ctx, cfg_gelu, &mut rng).unwrap();
        let (gelu_out, _) = blk_gelu
            .forward_looped(&ctx, &x, core::slice::from_ref(&c_single), false)
            .unwrap();
        assert!(all_finite(&gelu_out.to_f32_vec(&ctx).unwrap()));
        blk_gelu.zero_init_adaln(&ctx).unwrap();
        let (id_out, _) = blk_gelu
            .forward_looped(&ctx, &x, core::slice::from_ref(&c_single), false)
            .unwrap();
        assert!(max_abs_diff(&id_out.to_f32_vec(&ctx).unwrap(), &x_data) < 1e-6);
    }

    #[test]
    fn dual_loop_state_carry_horizontal_vertical_gating_and_bounds() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut rng = SplitMix64::new(303);
        let carry = DualLoopStateCarry::new(&ctx, 12, 1e-6, &mut rng).unwrap();

        let (b, s, d) = (2usize, 4, 12);
        let cur_v: Vec<f32> = (0..b * s * d).map(|i| ((i as f32) * 0.11).sin()).collect();
        let h_prev_v: Vec<f32> = (0..b * s * d).map(|i| 2.0 + ((i as f32) * 0.19).cos()).collect();
        let v_prev_v: Vec<f32> = (0..b * s * d).map(|i| -2.0 + ((i as f32) * 0.29).sin()).collect();

        let h_cur = DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &cur_v).unwrap();
        let h_step =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &h_prev_v).unwrap();
        let h_loop =
            DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &v_prev_v).unwrap();

        // None + None -> exact identity
        let out_none = carry.carry_step(&ctx, &h_cur, None, None).unwrap();
        assert_eq!(max_abs_diff(&out_none.to_f32_vec(&ctx).unwrap(), &cur_v), 0.0);

        // Horizontal only, Vertical only, and Both
        let out_h = carry.carry_step(&ctx, &h_cur, Some(&h_step), None).unwrap();
        let out_v = carry.carry_step(&ctx, &h_cur, None, Some(&h_loop)).unwrap();
        let out_hv = carry.carry_step(&ctx, &h_cur, Some(&h_step), Some(&h_loop)).unwrap();

        let vh = out_h.to_f32_vec(&ctx).unwrap();
        let vv = out_v.to_f32_vec(&ctx).unwrap();
        let vhv = out_hv.to_f32_vec(&ctx).unwrap();
        assert!(all_finite(&vh) && all_finite(&vv) && all_finite(&vhv));

        // Distinct non-trivial carries along horizontal, vertical, and combined axes
        assert!(max_abs_diff(&vh, &cur_v) > 1e-2);
        assert!(max_abs_diff(&vv, &cur_v) > 1e-2);
        assert!(max_abs_diff(&vhv, &vh) > 1e-2);
        assert!(max_abs_diff(&vhv, &vv) > 1e-2);

        // Strict convex boundedness: every output element lies within [min, max] of inputs
        for i in 0..vhv.len() {
            let lo = cur_v[i].min(h_prev_v[i]).min(v_prev_v[i]) - 1e-5;
            let hi = cur_v[i].max(h_prev_v[i]).max(v_prev_v[i]) + 1e-5;
            assert!(
                vhv[i] >= lo && vhv[i] <= hi,
                "carry output out of convex hull at {i}: {} not in [{lo}, {hi}]",
                vhv[i]
            );
        }

        // Fixed-point invariance: carrying identical tensors preserves exact value
        let out_fp = carry
            .carry_step(&ctx, &h_cur, Some(&h_cur), Some(&h_cur))
            .unwrap();
        assert!(max_abs_diff(&out_fp.to_f32_vec(&ctx).unwrap(), &cur_v) < 1e-6);
    }

    #[test]
    fn latent_cycle_shift_schedule_bit_identical_roundtrip_and_offsets() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let (b, f, s, d) = (2usize, 8, 3, 4);
        let data: Vec<f32> = (0..b * f * s * d)
            .map(|i| (i as f32) * 0.37 - 11.25)
            .collect();
        let x = DenseTensor::from_f32_slice(&ctx, &[b as i64, f as i64, s as i64, d as i64], &data)
            .unwrap();

        assert_eq!(LatentCycleShiftSchedule::step_shift_offset(0, 8, 3), 0);
        assert_eq!(LatentCycleShiftSchedule::step_shift_offset(1, 8, 3), 3);
        assert_eq!(LatentCycleShiftSchedule::step_shift_offset(3, 8, 3), 1);

        for shift in [0usize, 1, 3, 7, 8, 19] {
            let shifted = LatentCycleShiftSchedule::shift_frames(&ctx, &x, shift).unwrap();
            let shifted_vals = shifted.to_f32_vec(&ctx).unwrap();

            // Check exact cyclic mapping: shifted[bi, fi, si, di] == x[bi, (fi + shift) % f, si, di]
            for bi in 0..b {
                for fi in 0..f {
                    let src_f = (fi + shift) % f;
                    for si in 0..s {
                        for di in 0..d {
                            let dst_idx = (((bi * f + fi) * s + si) * d) + di;
                            let src_idx = (((bi * f + src_f) * s + si) * d) + di;
                            assert_eq!(
                                shifted_vals[dst_idx].to_bits(),
                                data[src_idx].to_bits(),
                                "cyclic shift mismatch for shift={shift}"
                            );
                        }
                    }
                }
            }

            let restored = LatentCycleShiftSchedule::unshift_frames(&ctx, &shifted, shift).unwrap();
            let restored_vals = restored.to_f32_vec(&ctx).unwrap();
            for (idx, (&got, &want)) in restored_vals.iter().zip(data.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "unshift(shift(x, {shift}), {shift}) not bit-identical at idx={idx}"
                );
            }
        }
    }

    #[test]
    fn mobius_decoupled_block_single_shared_ffn_pool_and_backward_residual() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut rng = SplitMix64::new(404);

        // Compare M=1 vs M=3 reasoners sharing ONE FFN memory pool of 4 experts (top-2)
        let cfg_1 = MobiusDecoupledConfig::standard(16, 32, 4, 1, 4, 2);
        let cfg_3 = MobiusDecoupledConfig::standard(16, 32, 4, 3, 4, 2);

        let blk_1 = MobiusDecoupledBlock::new(&ctx, cfg_1, &mut rng).unwrap();
        let blk_3 = MobiusDecoupledBlock::new(&ctx, cfg_3, &mut rng).unwrap();

        let count_params = |m: &dyn Module| -> usize {
            m.param_refs().iter().map(|t| t.numel()).sum()
        };
        let pool_params = count_params(blk_3.shared_memory().as_ref());
        let single_reasoner_params = count_params(&blk_3.reasoners[0]);
        let delta_params = count_params(&blk_3) - count_params(&blk_1);

        // Scaling from M=1 -> M=3 adds ONLY 2 attention reasoners (ZERO FFN memory duplication!)
        assert_eq!(
            delta_params,
            2 * single_reasoner_params,
            "FFN parameters were duplicated across reasoners!"
        );
        assert!(pool_params > single_reasoner_params);

        // Also verify external multi-block Arc sharing points to the exact same memory pool instance
        let blk_peer = MobiusDecoupledBlock::with_shared_memory(
            &ctx,
            cfg_3,
            Arc::clone(blk_3.shared_memory()),
            &mut rng,
        )
        .unwrap();
        assert!(Arc::ptr_eq(blk_3.shared_memory(), blk_peer.shared_memory()));

        // Run dynamic latent reasoning for 2 loops across M=3 reasoners (= 6 shared-memory queries)
        let (b, s, d) = (2usize, 5, 16);
        let x_data: Vec<f32> = (0..b * s * d)
            .map(|i| ((i as f32) * 0.21).cos() * 0.7)
            .collect();
        let x = DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &x_data).unwrap();

        let out = blk_3.forward_reasoning(&ctx, &x, 2, None, None).unwrap();
        assert_eq!(&out.hidden.dims()[..3], &[b, s, d]);
        assert_eq!(out.loop_states.len(), 2);
        assert_eq!(out.expert_routing_history.len(), 2 * 3);
        assert!(!out.carrier_snapshots.is_empty());
        assert!(out.carrier_snapshots.len() <= cfg_3.carrier_capacity);

        // Every routing history entry selects top_k = 2 valid experts per token
        for routes in &out.expert_routing_history {
            assert_eq!(routes.len(), b * s * cfg_3.memory_top_k);
            assert!(routes.iter().all(|&eid| eid < cfg_3.num_memory_experts));
        }

        let h0 = out.loop_states[0].to_f32_vec(&ctx).unwrap();
        let h1 = out.loop_states[1].to_f32_vec(&ctx).unwrap();
        assert!(all_finite(&h0) && all_finite(&h1));
        assert!(max_abs_diff(&x_data, &h0) > 1e-4);
        assert!(max_abs_diff(&h0, &h1) > 1e-4);

        // Verify MobiusBackwardResidual explicitly revisits shallow anchor (slot 0 preserved)
        let anchor_vals = out.carrier_snapshots[0].to_f32_vec(&ctx).unwrap();
        assert_eq!(max_abs_diff(&anchor_vals, &x_data), 0.0);

        // Verify stateful MobiusBackwardResidual ring wrap-around preserves slot 0 shallow anchor
        let mut bwd = MobiusBackwardResidual::new(&ctx, d, 3, 1e-6, &mut rng).unwrap();
        bwd.push_carrier(x.clone()).unwrap();
        let mut cur = x.clone();
        for _ in 0..5 {
            cur = bwd.step_and_fuse(&ctx, &cur).unwrap();
        }
        assert_eq!(bwd.carrier_count(), 3);
        assert_eq!(
            max_abs_diff(&bwd.carriers()[0].to_f32_vec(&ctx).unwrap(), &x_data),
            0.0
        );
        assert!(all_finite(&cur.to_f32_vec(&ctx).unwrap()));
    }

    #[test]
    fn rtc_chunk_stitcher_bit_exact_prefix_and_smooth_boundary_continuity() {
        let horizon = 12usize;
        let action_dim = 4usize;
        let committed_prefix_len = 3usize;
        let delay_steps = 4usize;
        let decay = 1.5f32;

        // Previous chunk constant 0.0; proposed chunk constant 10.0 (sharp step discontinuity!)
        let mut prev_chunk = vec![0.0f32; horizon * action_dim];
        for t in 0..horizon {
            for a in 0..action_dim {
                prev_chunk[t * action_dim + a] = (a as f32) * 0.25;
            }
        }
        let proposed_chunk: Vec<f32> = prev_chunk.iter().map(|&v| v + 10.0).collect();

        let stitched = RtcChunkStitcher::blend_prefix_inpaint(
            &prev_chunk,
            &proposed_chunk,
            horizon,
            action_dim,
            committed_prefix_len,
            delay_steps,
            decay,
        )
        .unwrap();
        assert_eq!(stitched.len(), horizon * action_dim);

        // 1. Committed prefix 0..3 is bit-for-bit identical to prev_chunk
        for t in 0..committed_prefix_len {
            for a in 0..action_dim {
                let idx = t * action_dim + a;
                assert_eq!(stitched[idx].to_bits(), prev_chunk[idx].to_bits());
            }
        }

        // 2. Fresh suffix 7..12 is bit-for-bit identical to proposed_chunk
        for t in (committed_prefix_len + delay_steps)..horizon {
            for a in 0..action_dim {
                let idx = t * action_dim + a;
                assert_eq!(stitched[idx].to_bits(), proposed_chunk[idx].to_bits());
            }
        }

        // 3. Smooth monotonic transition across window 2 -> 3 -> 4 -> 5 -> 6 -> 7
        for a in 0..action_dim {
            let mut prev_val = stitched[(committed_prefix_len - 1) * action_dim + a];
            let mut max_step_jump = 0.0f32;
            for t in committed_prefix_len..=(committed_prefix_len + delay_steps) {
                let cur_val = stitched[t * action_dim + a];
                assert!(
                    cur_val > prev_val,
                    "expected monotonic blend transition at t={t}, a={a}: {cur_val} <= {prev_val}"
                );
                max_step_jump = max_step_jump.max(cur_val - prev_val);
                prev_val = cur_val;
            }
            // Every step jump is far smaller than raw 10.0 discontinuity
            assert!(
                max_step_jump < 5.0,
                "boundary jump too large: {max_step_jump}"
            );
        }

        // 4. Training-Time RTC prefix mask: 1.0 on prefix, 0.0 on predicted suffix
        let mask = RtcChunkStitcher::build_rtc_training_prefix_mask(horizon, 5);
        assert_eq!(mask.len(), horizon);
        assert_eq!(&mask[..5], &[1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(&mask[5..], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        // Clamps safely when simulated_delay > horizon
        assert_eq!(
            RtcChunkStitcher::build_rtc_training_prefix_mask(4, 10),
            vec![1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn taylor_seer_forecaster_quadratic_and_cubic_exactness() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let (b, s, d) = (2usize, 3, 4);
        let n_elems = b * s * d;

        // Per-element quadratic trajectory F_i(t) = a_i + b_i * t + c_i * t^2
        let eval_quad = |t: f32| -> Vec<f32> {
            (0..n_elems)
                .map(|i| {
                    let a = ((i as f32) * 0.31).sin();
                    let b_coef = ((i as f32) * 0.53).cos() * 1.5;
                    let c_coef = ((i as f32) * 0.17 - 1.2) * 0.7;
                    a + b_coef * t + c_coef * t * t
                })
                .collect()
        };

        // Test order = 2 on NON-UNIFORM reverse diffusion timesteps t = [1.0, 0.65, 0.35] -> forecast t = 0.10
        let mut forecaster = TaylorSeerForecaster::new(2).unwrap();
        assert!(forecaster.is_empty());
        for &t in &[1.0f32, 0.65, 0.35] {
            let tensor =
                DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &eval_quad(t))
                    .unwrap();
            forecaster.observe(t, tensor).unwrap();
        }
        assert_eq!(forecaster.len(), 3);

        let pred = forecaster.forecast(&ctx, 0.10).unwrap();
        let pred_vals = pred.to_f32_vec(&ctx).unwrap();
        let true_vals = eval_quad(0.10);
        let err = max_abs_diff(&pred_vals, &true_vals);
        assert!(
            err < 1e-4,
            "TaylorSeer order=2 quadratic forecast error {err} >= 1e-4"
        );

        // Also test via dyn FeatureCacheForecaster trait object for order = 3 cubic exactness
        let eval_cubic = |t: f32| -> Vec<f32> {
            (0..n_elems)
                .map(|i| {
                    let a = 0.5 - (i as f32) * 0.05;
                    let b_c = 1.2 * ((i as f32) * 0.2).sin();
                    let c_c = -0.8 * ((i as f32) * 0.3).cos();
                    let d_c = 0.4 * ((i as f32) * 0.1 + 0.3);
                    a + b_c * t + c_c * t * t + d_c * t * t * t
                })
                .collect()
        };
        let mut boxed: Box<dyn FeatureCacheForecaster> =
            Box::new(TaylorSeerForecaster::new(3).unwrap());
        for &t in &[1.0f32, 0.8, 0.5, 0.25] {
            let tensor =
                DenseTensor::from_f32_slice(&ctx, &[b as i64, s as i64, d as i64], &eval_cubic(t))
                    .unwrap();
            boxed.observe(t, tensor).unwrap();
        }
        let pred3 = boxed.forecast(&ctx, 0.05).unwrap().to_f32_vec(&ctx).unwrap();
        let err3 = max_abs_diff(&pred3, &eval_cubic(0.05));
        assert!(
            err3 < 1e-4,
            "TaylorSeer order=3 cubic forecast error {err3} >= 1e-4"
        );

        // Order bounds validation
        assert!(TaylorSeerForecaster::new(0).is_err());
        assert!(TaylorSeerForecaster::new(4).is_err());
    }
}
