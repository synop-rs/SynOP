//! Phase 2 Diffusion & Flow Matching Building Blocks (`NoiseFlowScheduler` + `ConditionedDiTBlock`):
//! - `NoiseFlowScheduler`: Counter-based stateless Gaussian sampling via Layer 0 `synop_dtype::Philox4x32`
//!   (bit-identical across CPU, GPU, and distributed workers), sinusoidal timestep embeddings,
//!   forward noising (`add_noise`), and reverse stepping for DDPM, DDIM, and Rectified Flow
//!   (SD3 / Flux / Wan / Sora / Pi0 VLA Flow Matching).
//! - `ConditionedDiTBlock`: AdaLN-Zero Diffusion Transformer block (`shift/scale/gate` for MSA & MLP
//!   zero-initialized so residual path starts as exact identity), supporting self-attention, optional
//!   text/multimodal cross-attention, SwiGLU or GELU FFN, full Layer 3 `PortModule` SPI, and
//!   `ParamOverlay` (LoRA / Quant) propagation.

use synop_compute::{
    activation, add, binary_broadcast, layernorm, randn_like, randn_philox, randn_tensor,
    sample_logit_normal_timesteps, slice_dim, swiglu, ActivationOp, BinaryBroadcastOp,
    ComputeContext, ComputeError, ComputeResult, DenseTensor, GeneratorArg,
};
use synop_dtype::{PhiloxKey, RngDomain};

use crate::layers::{Linear, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};
use crate::universal_attn::{
    gated_residual, modulate_adaln, AttentionMaskMode, PositionEncodingKind, UniversalAttention,
    UniversalAttentionConfig,
};

/// Noise / flow integration schedule family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NoiseScheduleKind {
    /// DDPM linear beta schedule (`beta_start..=beta_end` over `num_train_steps`).
    DdpmLinear {
        num_train_steps: usize,
        beta_start: f32,
        beta_end: f32,
    },
    /// DDPM/DDIM cosine schedule (Nichol & Dhariwal 2021).
    DdpmCosine {
        num_train_steps: usize,
        s: f32,
    },
    /// DDIM deterministic (`eta = 0.0`) or stochastic (`0 < eta <= 1`) sampler over linear alphas.
    Ddim {
        num_train_steps: usize,
        beta_start: f32,
        beta_end: f32,
        eta: f32,
    },
    /// Rectified Flow / Flow Matching (`x_t = (1 - t) * x_0 + t * eps`, velocity `v = eps - x_0`,
    /// Euler step `x_{t_next} = x_t + (t_next - t_curr) * v_pred`, SD3 / Flux / Wan / Pi0).
    RectifiedFlow {
        /// Time-shifting parameter (1.0 = uniform; >1.0 shifts resolution toward high noise as in SD3/Flux).
        shift: f32,
    },
}

/// HuggingFace `diffusers` model output parameterization (`DDPMScheduler` / `DDIMScheduler`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PredictionType {
    /// Model predicts additive Gaussian noise `epsilon` (default DDPM/SD1.5/SDXL).
    #[default]
    Epsilon,
    /// Model predicts clean sample `x_0` directly.
    Sample,
    /// Imagen Video / SD2.1 / SVD velocity prediction: `v = sqrt(alpha_bar)*eps - sqrt(1-alpha_bar)*x_0`.
    VPrediction,
}

/// HuggingFace `diffusers` DDPM posterior variance schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VarianceType {
    /// Analytical posterior variance `beta_tilde_t = (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t) * beta_t`.
    #[default]
    FixedSmall,
    /// Upper-bound variance `beta_t = 1 - alpha_bar_t / alpha_bar_{t-1}` (Ho et al. 2020).
    FixedLarge,
}

/// HuggingFace `diffusers` training-time noise augmentation config
/// (`train_text_to_image.py` Offset Noise + Input Perturbation).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct NoiseInjectionConfig {
    /// Guttenberg (2023) Offset Noise scale (`0.0` disabled; typical `0.05..0.1`).
    /// Adds channel-broadcasted `noise_offset * N(0, 1)` of shape `[B, C, 1, ...]` to BOTH
    /// input noise and training target so dark/bright global brightness is learnable.
    pub noise_offset: f32,
    /// Ning et al. (2023) Input Perturbation scale (`0.0` disabled; typical `0.1`).
    /// Perturbs ONLY the forward input `x_t` noise (`new_noise = noise + gamma * N(0, 1)`)
    /// while keeping the regression target as the unperturbed `noise`, reducing exposure bias!
    pub input_perturbation: f32,
}

/// Karras et al. EDM / HuggingFace `FlowMatchEulerDiscreteScheduler` stochastic churn parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowChurnConfig {
    pub s_churn: f32,
    pub s_tmin: f32,
    pub s_tmax: f32,
    pub s_noise: f32,
}

impl Default for FlowChurnConfig {
    fn default() -> Self {
        Self {
            s_churn: 0.0,
            s_tmin: 0.0,
            s_tmax: f32::INFINITY,
            s_noise: 1.0,
        }
    }
}

/// Extended reverse-step options mirroring HuggingFace `diffusers` schedulers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffusionStepOptions {
    pub prediction_type: PredictionType,
    pub variance_type: VarianceType,
    /// Optional symmetric clipping of `pred_x0` to `[-clip, +clip]` (e.g., `Some(1.0)`).
    pub clip_sample: Option<f32>,
    /// Optional Imagen dynamic thresholding quantile ratio (e.g., `Some(0.995)`).
    pub dynamic_thresholding_ratio: Option<f32>,
    /// Optional Karras / FlowMatch stochastic churn parameters (used for `RectifiedFlow`).
    pub flow_churn: FlowChurnConfig,
    /// Total inference steps (used by `FlowChurnConfig` `gamma = min(s_churn / num_steps, sqrt(2)-1)`).
    pub num_inference_steps: usize,
}

impl Default for DiffusionStepOptions {
    fn default() -> Self {
        Self {
            prediction_type: PredictionType::Epsilon,
            variance_type: VarianceType::FixedSmall,
            clip_sample: None,
            dynamic_thresholding_ratio: None,
            flow_churn: FlowChurnConfig::default(),
            num_inference_steps: 50,
        }
    }
}

/// Stateless, deterministic Diffusion / Flow-Matching scheduler powered by Layer 0 `Philox4x32`.
#[derive(Clone, Debug)]
pub struct NoiseFlowScheduler {
    pub kind: NoiseScheduleKind,
    /// Precomputed `alpha_bar[t]` for discrete DDPM/DDIM schedules (empty for `RectifiedFlow`).
    alpha_cumprod: Vec<f32>,
}

impl NoiseFlowScheduler {
    pub fn new(kind: NoiseScheduleKind) -> ComputeResult<Self> {
        let alpha_cumprod = match kind {
            NoiseScheduleKind::DdpmLinear {
                num_train_steps,
                beta_start,
                beta_end,
            }
            | NoiseScheduleKind::Ddim {
                num_train_steps,
                beta_start,
                beta_end,
                ..
            } => {
                if num_train_steps < 2 || beta_start <= 0.0 || beta_end >= 1.0 || beta_start >= beta_end {
                    return Err(ComputeError::InvalidArgument(
                        "Invalid DDPM/DDIM linear beta schedule parameters",
                    ));
                }
                let mut acp = Vec::with_capacity(num_train_steps);
                let mut prod = 1.0f32;
                for i in 0..num_train_steps {
                    let frac = (i as f32) / ((num_train_steps - 1) as f32);
                    let beta = beta_start + frac * (beta_end - beta_start);
                    prod *= 1.0 - beta;
                    acp.push(prod.clamp(1e-6, 1.0));
                }
                acp
            }
            NoiseScheduleKind::DdpmCosine { num_train_steps, s } => {
                if num_train_steps < 2 || s < 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "Invalid DDPM cosine schedule parameters",
                    ));
                }
                let f0 = ((s / (1.0 + s)) * core::f32::consts::FRAC_PI_2).cos().powi(2);
                let mut acp = Vec::with_capacity(num_train_steps);
                for i in 0..num_train_steps {
                    let t = ((i + 1) as f32) / (num_train_steps as f32);
                    let ft = (((t + s) / (1.0 + s)) * core::f32::consts::FRAC_PI_2)
                        .cos()
                        .powi(2);
                    acp.push((ft / f0).clamp(1e-5, 0.9999));
                }
                acp
            }
            NoiseScheduleKind::RectifiedFlow { shift } => {
                if shift <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "RectifiedFlow shift must be > 0",
                    ));
                }
                Vec::new()
            }
        };
        Ok(Self { kind, alpha_cumprod })
    }

    pub fn rectified_flow(shift: f32) -> ComputeResult<Self> {
        Self::new(NoiseScheduleKind::RectifiedFlow { shift })
    }

    pub fn ddim_default(num_train_steps: usize, eta: f32) -> ComputeResult<Self> {
        Self::new(NoiseScheduleKind::Ddim {
            num_train_steps,
            beta_start: 0.00085,
            beta_end: 0.012,
            eta,
        })
    }

    /// Generates standard normal `N(0, 1)` tensor via L0/L1 stateless counter-based `Philox4x32`
    /// + 53-bit paired Box-Muller transform (domain-separated under `RngDomain::DIFFUSION_INIT`,
    /// bit-exact across CPU and GPU for identical `(seed, counter)`).
    pub fn sample_gaussian(
        ctx: &ComputeContext,
        shape: &[i64],
        seed: u64,
        counter: u64,
    ) -> ComputeResult<DenseTensor> {
        let key = PhiloxKey::from_seed_domain_stream(seed, RngDomain::DIFFUSION_INIT, counter);
        randn_philox(ctx, shape, key, 0.0, 1.0)
    }

    /// Generates standard normal `N(0, 1)` tensor from an explicit caller-derived [`PhiloxKey`].
    pub fn sample_gaussian_with_key(
        ctx: &ComputeContext,
        shape: &[i64],
        key: PhiloxKey,
    ) -> ComputeResult<DenseTensor> {
        randn_philox(ctx, shape, key, 0.0, 1.0)
    }

    /// Samples SD3 / Flux / Wan / Pi0 Rectified Flow Logit-Normal training timesteps in `(0, 1)`:
    /// `t = sigmoid(mean + std * N(0, 1))`.
    pub fn sample_logit_normal_timesteps(
        batch: usize,
        mean: f32,
        std: f32,
        seed: u64,
        step_idx: u64,
    ) -> Vec<f32> {
        sample_logit_normal_timesteps(batch, mean, std, seed, step_idx)
    }

    /// Generates descending normalized timesteps in `[1.0 -> 0.0]` (`len == num_inference_steps + 1`,
    /// where `ts[i]` is current `t` and `ts[i+1]` is next `t`, ending cleanly at `0.0`).
    pub fn timesteps(&self, num_inference_steps: usize) -> ComputeResult<Vec<f32>> {
        if num_inference_steps == 0 {
            return Err(ComputeError::InvalidArgument(
                "num_inference_steps must be >= 1",
            ));
        }
        let mut ts = Vec::with_capacity(num_inference_steps + 1);
        match self.kind {
            NoiseScheduleKind::RectifiedFlow { shift } => {
                for i in 0..=num_inference_steps {
                    let lin = 1.0 - (i as f32) / (num_inference_steps as f32);
                    let shifted = if (shift - 1.0).abs() < 1e-6 || lin <= 0.0 || lin >= 1.0 {
                        lin
                    } else {
                        (shift * lin) / (1.0 + (shift - 1.0) * lin)
                    };
                    ts.push(shifted);
                }
            }
            _ => {
                for i in 0..=num_inference_steps {
                    ts.push(1.0 - (i as f32) / (num_inference_steps as f32));
                }
            }
        }
        Ok(ts)
    }

    /// Evaluates `alpha_bar(t_norm)` for discrete schedules (`t_norm` in `[0.0, 1.0]`).
    pub fn alpha_bar(&self, t_norm: f32) -> f32 {
        if self.alpha_cumprod.is_empty() {
            return (1.0 - t_norm.clamp(0.0, 1.0)).powi(2);
        }
        if t_norm <= 0.0 {
            return 1.0;
        }
        let max_idx = self.alpha_cumprod.len() - 1;
        let idx = ((t_norm.clamp(0.0, 1.0) * (max_idx as f32)).round() as usize).min(max_idx);
        self.alpha_cumprod[idx]
    }

    /// Forward noising process (`x_0, eps, t_norm` -> `x_t`) via pure Layer 1 tensor ops.
    pub fn add_noise(
        &self,
        ctx: &ComputeContext,
        clean_x0: &DenseTensor,
        noise: &DenseTensor,
        t_norm: f32,
    ) -> ComputeResult<DenseTensor> {
        let t = t_norm.clamp(0.0, 1.0);
        let (c_x0, c_eps) = match self.kind {
            NoiseScheduleKind::RectifiedFlow { .. } => (1.0 - t, t),
            _ => {
                let ab = self.alpha_bar(t);
                (ab.sqrt(), (1.0 - ab).sqrt())
            }
        };
        let s0 = DenseTensor::from_f32_slice(ctx, &[1], &[c_x0])?;
        let s1 = DenseTensor::from_f32_slice(ctx, &[1], &[c_eps])?;
        let term0 = binary_broadcast(ctx, clean_x0, &s0, BinaryBroadcastOp::Mul)?;
        let term1 = binary_broadcast(ctx, noise, &s1, BinaryBroadcastOp::Mul)?;
        add(ctx, &term0, &term1)
    }

    /// HuggingFace `diffusers` training-time noise preparation (`prepare_training_noise`):
    /// generates base noise via `randn_tensor`, applies optional **Offset Noise** (`[B, C, 1, ...]`
    /// channel-broadcasted) and optional **Input Perturbation** (applied ONLY to forward input
    /// noise while keeping the regression target unperturbed!).
    ///
    /// Returns `(input_noise_for_add_noise, target_noise_for_loss)`.
    pub fn prepare_training_noise(
        ctx: &ComputeContext,
        clean_x0: &DenseTensor,
        cfg: NoiseInjectionConfig,
        mut gen: GeneratorArg<'_>,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        let rank = clean_x0.rank();
        let shape: Vec<i64> = clean_x0.dims()[..rank].iter().map(|&d| d as i64).collect();
        let mut base_noise = randn_tensor(
            ctx,
            &shape,
            match &mut gen {
                GeneratorArg::DefaultSeed(s) => GeneratorArg::DefaultSeed(*s),
                GeneratorArg::Single(g) => GeneratorArg::Single(g),
                GeneratorArg::Batch(gs) => GeneratorArg::Batch(gs),
            },
        )?;

        if cfg.noise_offset != 0.0 && rank >= 2 {
            // Channel-wise global offset shape `[B, C, 1, ...]` broadcasted across spatial/token dims!
            let mut off_shape = vec![1i64; rank];
            off_shape[0] = shape[0];
            off_shape[1] = shape[1];
            let off_raw = randn_tensor(
                ctx,
                &off_shape,
                match &mut gen {
                    GeneratorArg::DefaultSeed(s) => GeneratorArg::DefaultSeed(s.wrapping_add(0x0FF5_E701)),
                    GeneratorArg::Single(g) => GeneratorArg::Single(g),
                    GeneratorArg::Batch(gs) => GeneratorArg::Batch(gs),
                },
            )?;
            let scale_t = DenseTensor::from_f32_slice(ctx, &[1], &[cfg.noise_offset])?;
            let off_scaled = binary_broadcast(ctx, &off_raw, &scale_t, BinaryBroadcastOp::Mul)?;
            base_noise = binary_broadcast(ctx, &base_noise, &off_scaled, BinaryBroadcastOp::Add)?;
        }

        let input_noise = if cfg.input_perturbation != 0.0 {
            let pert_raw = randn_like(
                ctx,
                clean_x0,
                match &mut gen {
                    GeneratorArg::DefaultSeed(s) => GeneratorArg::DefaultSeed(s.wrapping_add(0x1497_E802)),
                    GeneratorArg::Single(g) => GeneratorArg::Single(g),
                    GeneratorArg::Batch(gs) => GeneratorArg::Batch(gs),
                },
            )?;
            let gamma_t = DenseTensor::from_f32_slice(ctx, &[1], &[cfg.input_perturbation])?;
            let pert_scaled = binary_broadcast(ctx, &pert_raw, &gamma_t, BinaryBroadcastOp::Mul)?;
            add(ctx, &base_noise, &pert_scaled)?
        } else {
            base_noise.clone()
        };

        Ok((input_noise, base_noise))
    }

    /// HuggingFace `diffusers::DDPMScheduler::add_noise` / `FlowMatch::scale_noise` with
    /// **per-batch timesteps** (`timesteps.len() == clean_x0.dims()[0]`), broadcasting each
    /// sample's `(sqrt_alpha_bar[t_b], sqrt_one_minus_alpha_bar[t_b])` across `[B, 1, ...]`.
    pub fn add_noise_batch(
        &self,
        ctx: &ComputeContext,
        clean_x0: &DenseTensor,
        noise: &DenseTensor,
        timesteps: &[f32],
    ) -> ComputeResult<DenseTensor> {
        let rank = clean_x0.rank();
        if rank == 0 || timesteps.len() != clean_x0.dims()[0] {
            return Err(ComputeError::InvalidArgument(
                "add_noise_batch timesteps length must match batch dimension clean_x0.dims()[0]",
            ));
        }
        let b = timesteps.len();
        let mut c0_vec = Vec::with_capacity(b);
        let mut c1_vec = Vec::with_capacity(b);
        for &t_raw in timesteps {
            let t = t_raw.clamp(0.0, 1.0);
            let (c0, c1) = match self.kind {
                NoiseScheduleKind::RectifiedFlow { .. } => (1.0 - t, t),
                _ => {
                    let ab = self.alpha_bar(t);
                    (ab.sqrt(), (1.0 - ab).sqrt())
                }
            };
            c0_vec.push(c0);
            c1_vec.push(c1);
        }
        let mut bc_shape = vec![1i64; rank];
        bc_shape[0] = b as i64;
        let c0_t = DenseTensor::from_f32_slice(ctx, &bc_shape, &c0_vec)?;
        let c1_t = DenseTensor::from_f32_slice(ctx, &bc_shape, &c1_vec)?;
        let term0 = binary_broadcast(ctx, clean_x0, &c0_t, BinaryBroadcastOp::Mul)?;
        let term1 = binary_broadcast(ctx, noise, &c1_t, BinaryBroadcastOp::Mul)?;
        add(ctx, &term0, &term1)
    }

    /// HuggingFace `diffusers::DDPMScheduler::get_velocity` training target:
    /// - DDPM / DDIM (`v_prediction`): `v[b] = sqrt(alpha_bar[t_b]) * noise[b] - sqrt(1 - alpha_bar[t_b]) * clean_x0[b]`
    /// - Rectified Flow: `v[b] = noise[b] - clean_x0[b]`.
    pub fn get_velocity(
        &self,
        ctx: &ComputeContext,
        clean_x0: &DenseTensor,
        noise: &DenseTensor,
        timesteps: &[f32],
    ) -> ComputeResult<DenseTensor> {
        let rank = clean_x0.rank();
        if rank == 0 || timesteps.len() != clean_x0.dims()[0] {
            return Err(ComputeError::InvalidArgument(
                "get_velocity timesteps length must match batch dimension",
            ));
        }
        match self.kind {
            NoiseScheduleKind::RectifiedFlow { .. } => {
                binary_broadcast(ctx, noise, clean_x0, BinaryBroadcastOp::Sub)
            }
            _ => {
                let b = timesteps.len();
                let mut sa = Vec::with_capacity(b);
                let mut sb = Vec::with_capacity(b);
                for &t_raw in timesteps {
                    let ab = self.alpha_bar(t_raw.clamp(0.0, 1.0));
                    sa.push(ab.sqrt());
                    sb.push((1.0 - ab).sqrt());
                }
                let mut bc_shape = vec![1i64; rank];
                bc_shape[0] = b as i64;
                let sa_t = DenseTensor::from_f32_slice(ctx, &bc_shape, &sa)?;
                let sb_t = DenseTensor::from_f32_slice(ctx, &bc_shape, &sb)?;
                let p1 = binary_broadcast(ctx, noise, &sa_t, BinaryBroadcastOp::Mul)?;
                let p2 = binary_broadcast(ctx, clean_x0, &sb_t, BinaryBroadcastOp::Mul)?;
                binary_broadcast(ctx, &p1, &p2, BinaryBroadcastOp::Sub)
            }
        }
    }

    /// Extended HuggingFace `diffusers`-parity reverse step supporting:
    /// - All 3 `PredictionType`s (`Epsilon`, `Sample`, `VPrediction`)
    /// - `VarianceType` (`FixedSmall`, `FixedLarge`)
    /// - `clip_sample` & Imagen `dynamic_thresholding_ratio` on `pred_x0`
    /// - `FlowMatch` Karras `s_churn` stochastic injection
    /// - Per-batch or single [`GeneratorArg`] reproducible noise!
    #[allow(clippy::too_many_arguments)]
    pub fn step_ex(
        &self,
        ctx: &ComputeContext,
        model_output: &DenseTensor,
        t_curr: f32,
        t_next: f32,
        x_t: &DenseTensor,
        opts: DiffusionStepOptions,
        gen: GeneratorArg<'_>,
    ) -> ComputeResult<DenseTensor> {
        let shape_i64: Vec<i64> = x_t.dims()[..x_t.rank()].iter().map(|&d| d as i64).collect();
        match self.kind {
            NoiseScheduleKind::RectifiedFlow { .. } => {
                // Optional Karras EDM / FlowMatch stochastic churn before Euler integration.
                let churn = opts.flow_churn;
                let mut x_work = x_t.clone();
                let mut sigma_work = t_curr;
                if churn.s_churn > 0.0
                    && t_curr >= churn.s_tmin
                    && t_curr <= churn.s_tmax
                    && t_next > 1e-6
                {
                    let n_steps = opts.num_inference_steps.max(1) as f32;
                    let gamma = (churn.s_churn / n_steps).min(core::f32::consts::SQRT_2 - 1.0);
                    let sigma_hat = (t_curr * (1.0 + gamma)).min(1.0);
                    let noise_std = ((sigma_hat * sigma_hat - t_curr * t_curr).max(0.0)).sqrt()
                        * churn.s_noise;
                    if noise_std > 0.0 {
                        let eps = randn_tensor(ctx, &shape_i64, gen)?;
                        let s_t = DenseTensor::from_f32_slice(ctx, &[1], &[noise_std])?;
                        let pert = binary_broadcast(ctx, &eps, &s_t, BinaryBroadcastOp::Mul)?;
                        x_work = add(ctx, &x_work, &pert)?;
                        sigma_work = sigma_hat;
                    }
                }
                let dt = t_next - sigma_work;
                let dt_t = DenseTensor::from_f32_slice(ctx, &[1], &[dt])?;
                let delta = binary_broadcast(ctx, model_output, &dt_t, BinaryBroadcastOp::Mul)?;
                add(ctx, &x_work, &delta)
            }
            NoiseScheduleKind::Ddim { .. }
            | NoiseScheduleKind::DdpmLinear { .. }
            | NoiseScheduleKind::DdpmCosine { .. } => {
                let eff_eta = match self.kind {
                    NoiseScheduleKind::Ddim { eta, .. } => eta.clamp(0.0, 1.0),
                    _ => 1.0,
                };
                let ab_t = self.alpha_bar(t_curr).clamp(1e-6, 1.0);
                let ab_prev = if t_next <= 1e-6 {
                    1.0
                } else {
                    self.alpha_bar(t_next).clamp(1e-6, 1.0)
                };
                let sqrt_ab_t = ab_t.sqrt();
                let sqrt_1m_ab_t = (1.0 - ab_t).sqrt();

                // 1. Convert model_output -> (pred_x0, pred_eps) per `PredictionType`!
                let (mut pred_x0, pred_eps) = match opts.prediction_type {
                    PredictionType::Epsilon => {
                        let c_eps = DenseTensor::from_f32_slice(ctx, &[1], &[sqrt_1m_ab_t])?;
                        let inv_sa = DenseTensor::from_f32_slice(ctx, &[1], &[1.0 / sqrt_ab_t])?;
                        let se = binary_broadcast(ctx, model_output, &c_eps, BinaryBroadcastOp::Mul)?;
                        let num = binary_broadcast(ctx, x_t, &se, BinaryBroadcastOp::Sub)?;
                        let x0 = binary_broadcast(ctx, &num, &inv_sa, BinaryBroadcastOp::Mul)?;
                        (x0, model_output.clone())
                    }
                    PredictionType::Sample => {
                        let c_sa = DenseTensor::from_f32_slice(ctx, &[1], &[sqrt_ab_t])?;
                        let inv_s1m = DenseTensor::from_f32_slice(
                            ctx,
                            &[1],
                            &[1.0 / sqrt_1m_ab_t.max(1e-6)],
                        )?;
                        let sx0 = binary_broadcast(ctx, model_output, &c_sa, BinaryBroadcastOp::Mul)?;
                        let num = binary_broadcast(ctx, x_t, &sx0, BinaryBroadcastOp::Sub)?;
                        let eps = binary_broadcast(ctx, &num, &inv_s1m, BinaryBroadcastOp::Mul)?;
                        (model_output.clone(), eps)
                    }
                    PredictionType::VPrediction => {
                        // Diffusers exact formula:
                        // pred_x0  = sqrt(ab_t) * x_t - sqrt(1 - ab_t) * v
                        // pred_eps = sqrt(ab_t) * v   + sqrt(1 - ab_t) * x_t
                        let c_sa = DenseTensor::from_f32_slice(ctx, &[1], &[sqrt_ab_t])?;
                        let c_s1m = DenseTensor::from_f32_slice(ctx, &[1], &[sqrt_1m_ab_t])?;
                        let x0_a = binary_broadcast(ctx, x_t, &c_sa, BinaryBroadcastOp::Mul)?;
                        let x0_b = binary_broadcast(ctx, model_output, &c_s1m, BinaryBroadcastOp::Mul)?;
                        let x0 = binary_broadcast(ctx, &x0_a, &x0_b, BinaryBroadcastOp::Sub)?;
                        let ep_a = binary_broadcast(ctx, model_output, &c_sa, BinaryBroadcastOp::Mul)?;
                        let ep_b = binary_broadcast(ctx, x_t, &c_s1m, BinaryBroadcastOp::Mul)?;
                        let eps = add(ctx, &ep_a, &ep_b)?;
                        (x0, eps)
                    }
                };

                // 2. Optional Imagen dynamic thresholding or symmetric sample clipping on `pred_x0`.
                if let Some(ratio) = opts.dynamic_thresholding_ratio {
                    let mut host = pred_x0.to_f32_vec(ctx)?;
                    let b = shape_i64[0] as usize;
                    let per = host.len() / b.max(1);
                    for bi in 0..b {
                        let sl = &mut host[bi * per..(bi + 1) * per];
                        let mut abs_vals: Vec<f32> = sl.iter().map(|v| v.abs()).collect();
                        abs_vals.sort_by(|a, b| a.total_cmp(b));
                        let q_idx = (((abs_vals.len().saturating_sub(1)) as f32) * ratio.clamp(0.5, 1.0))
                            .round() as usize;
                        let s = abs_vals[q_idx].max(1.0);
                        for v in sl.iter_mut() {
                            *v = v.clamp(-s, s) / s;
                        }
                    }
                    pred_x0 = DenseTensor::from_f32_slice(ctx, &shape_i64, &host)?;
                } else if let Some(clip) = opts.clip_sample {
                    let mut host = pred_x0.to_f32_vec(ctx)?;
                    for v in &mut host {
                        *v = v.clamp(-clip, clip);
                    }
                    pred_x0 = DenseTensor::from_f32_slice(ctx, &shape_i64, &host)?;
                }

                // 3. Posterior variance per `VarianceType` (`FixedSmall` vs `FixedLarge`).
                let beta_step = (1.0 - ab_t / ab_prev).max(0.0);
                let variance = match opts.variance_type {
                    VarianceType::FixedSmall => {
                        (((1.0 - ab_prev) / (1.0 - ab_t).max(1e-6)) * beta_step).max(0.0)
                    }
                    VarianceType::FixedLarge => beta_step,
                };
                let sigma = if t_next <= 1e-6 || eff_eta == 0.0 {
                    0.0
                } else {
                    eff_eta * variance.sqrt()
                };
                let dir_coeff = (1.0 - ab_prev - sigma * sigma).max(0.0).sqrt();

                let c_x0 = DenseTensor::from_f32_slice(ctx, &[1], &[ab_prev.sqrt()])?;
                let c_dir = DenseTensor::from_f32_slice(ctx, &[1], &[dir_coeff])?;
                let part_x0 = binary_broadcast(ctx, &pred_x0, &c_x0, BinaryBroadcastOp::Mul)?;
                let part_dir = binary_broadcast(ctx, &pred_eps, &c_dir, BinaryBroadcastOp::Mul)?;
                let mut x_prev = add(ctx, &part_x0, &part_dir)?;

                if sigma > 0.0 {
                    let z = randn_tensor(ctx, &shape_i64, gen)?;
                    let c_sig = DenseTensor::from_f32_slice(ctx, &[1], &[sigma])?;
                    let noise_term = binary_broadcast(ctx, &z, &c_sig, BinaryBroadcastOp::Mul)?;
                    x_prev = add(ctx, &x_prev, &noise_term)?;
                }
                Ok(x_prev)
            }
        }
    }

    /// Reverse denoising / flow integration step (`x_t, model_output, t_curr -> t_next` -> `x_{t_next}`).
    /// - For `RectifiedFlow`, `model_output` is predicted velocity `v_theta(x_t, t)` and step is exact Euler:
    ///   `x_{t_next} = x_t + (t_next - t_curr) * v_theta`.
    /// - For `Ddim` / `Ddpm*`, `model_output` is predicted noise `eps_theta(x_t, t)`.
    pub fn step(
        &self,
        ctx: &ComputeContext,
        model_output: &DenseTensor,
        t_curr: f32,
        t_next: f32,
        x_t: &DenseTensor,
        stochastic_seed: Option<(u64, u64)>,
    ) -> ComputeResult<DenseTensor> {
        match self.kind {
            NoiseScheduleKind::RectifiedFlow { .. } => {
                let dt = t_next - t_curr; // negative when integrating 1 -> 0
                let dt_t = DenseTensor::from_f32_slice(ctx, &[1], &[dt])?;
                let delta = binary_broadcast(ctx, model_output, &dt_t, BinaryBroadcastOp::Mul)?;
                add(ctx, x_t, &delta)
            }
            NoiseScheduleKind::Ddim { .. }
            | NoiseScheduleKind::DdpmLinear { .. }
            | NoiseScheduleKind::DdpmCosine { .. } => {
                let eff_eta = match self.kind {
                    NoiseScheduleKind::Ddim { eta, .. } => eta.clamp(0.0, 1.0),
                    _ => 1.0,
                };
                let ab_t = self.alpha_bar(t_curr).clamp(1e-6, 1.0);
                let ab_prev = if t_next <= 1e-6 {
                    1.0
                } else {
                    self.alpha_bar(t_next).clamp(1e-6, 1.0)
                };
                let sqrt_ab_t = ab_t.sqrt();
                let sqrt_one_minus_ab_t = (1.0 - ab_t).sqrt();

                // pred_x0 = (x_t - sqrt(1 - ab_t) * eps) / sqrt(ab_t)
                let c_eps = DenseTensor::from_f32_slice(ctx, &[1], &[sqrt_one_minus_ab_t])?;
                let inv_sqrt_ab = DenseTensor::from_f32_slice(ctx, &[1], &[1.0 / sqrt_ab_t])?;
                let scaled_eps =
                    binary_broadcast(ctx, model_output, &c_eps, BinaryBroadcastOp::Mul)?;
                let numer = binary_broadcast(ctx, x_t, &scaled_eps, BinaryBroadcastOp::Sub)?;
                let pred_x0 = binary_broadcast(ctx, &numer, &inv_sqrt_ab, BinaryBroadcastOp::Mul)?;

                // DDIM sigma
                let sigma = if t_next <= 1e-6 || eff_eta == 0.0 {
                    0.0
                } else {
                    eff_eta
                        * (((1.0 - ab_prev) / (1.0 - ab_t)) * (1.0 - ab_t / ab_prev))
                            .max(0.0)
                            .sqrt()
                };
                let dir_coeff = (1.0 - ab_prev - sigma * sigma).max(0.0).sqrt();

                let c_x0 = DenseTensor::from_f32_slice(ctx, &[1], &[ab_prev.sqrt()])?;
                let c_dir = DenseTensor::from_f32_slice(ctx, &[1], &[dir_coeff])?;
                let part_x0 = binary_broadcast(ctx, &pred_x0, &c_x0, BinaryBroadcastOp::Mul)?;
                let part_dir =
                    binary_broadcast(ctx, model_output, &c_dir, BinaryBroadcastOp::Mul)?;
                let mut x_prev = add(ctx, &part_x0, &part_dir)?;

                if sigma > 0.0 {
                    let (seed, ctr) =
                        stochastic_seed.unwrap_or((0x51A0_D1F0, t_curr.to_bits() as u64));
                    let shape_i64: Vec<i64> =
                        x_t.dims()[..x_t.rank()].iter().map(|&d| d as i64).collect();
                    // Strictly domain-separated from `RngDomain::DIFFUSION_INIT` so `step(0)`
                    // never collides with initial noise `x_T` even for identical `(seed, 0)`!
                    let step_key =
                        PhiloxKey::from_seed_domain_stream(seed, RngDomain::DIFFUSION_STEP, ctr)
                            .fold_in(t_curr.to_bits() as u64);
                    let z = Self::sample_gaussian_with_key(ctx, &shape_i64, step_key)?;
                    let c_sig = DenseTensor::from_f32_slice(ctx, &[1], &[sigma])?;
                    let noise_term = binary_broadcast(ctx, &z, &c_sig, BinaryBroadcastOp::Mul)?;
                    x_prev = add(ctx, &x_prev, &noise_term)?;
                }
                Ok(x_prev)
            }
        }
    }

    /// Sinusoidal Fourier timestep embedding (`timesteps: &[f32]` of len `B` -> `[B, dim]`).
    pub fn sinusoidal_timestep_embedding(
        ctx: &ComputeContext,
        timesteps: &[f32],
        dim: usize,
        max_period: f32,
    ) -> ComputeResult<DenseTensor> {
        if timesteps.is_empty() || dim < 2 {
            return Err(ComputeError::InvalidArgument(
                "sinusoidal_timestep_embedding requires B >= 1 and dim >= 2",
            ));
        }
        let b = timesteps.len();
        let half = dim / 2;
        let log_period = max_period.ln();
        let mut out = vec![0.0f32; b * dim];
        for (bi, &t) in timesteps.iter().enumerate() {
            let base = bi * dim;
            for i in 0..half {
                let freq = (-(i as f32) * log_period / (half as f32)).exp();
                let arg = t * freq;
                out[base + i] = arg.cos();
                out[base + half + i] = arg.sin();
            }
        }
        DenseTensor::from_f32_slice(ctx, &[b as i64, dim as i64], &out)
    }
}

/// Configuration for [`ConditionedDiTBlock`] (Peebles & Xie 2023 / Flux / SD3 / Sora / Pi0).
#[derive(Clone, Copy, Debug)]
pub struct ConditionedDiTConfig {
    pub d_model: usize,
    pub d_cond: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub d_ff: usize,
    /// Optional cross-attention KV dimension (e.g. text encoder / VLM hidden dim).
    pub cross_attn_kv_dim: Option<usize>,
    pub qk_norm: bool,
    /// `true` = SwiGLU FFN (`w_gate`, `w_up`, `w_down`), `false` = GELU 2-layer FFN (`w_up`, `w_down`).
    pub use_swiglu: bool,
    pub mask_mode: AttentionMaskMode,
    pub pos_encoding: PositionEncodingKind,
    pub norm_eps: f32,
}

impl ConditionedDiTConfig {
    pub fn standard(d_model: usize, d_cond: usize, n_heads: usize, d_ff: usize) -> Self {
        Self {
            d_model,
            d_cond,
            n_heads,
            n_kv_heads: n_heads,
            d_ff,
            cross_attn_kv_dim: None,
            qk_norm: true,
            use_swiglu: true,
            mask_mode: AttentionMaskMode::Bidirectional,
            pos_encoding: PositionEncodingKind::None,
            norm_eps: 1e-6,
        }
    }
}

/// Diffusion Transformer (DiT) Block with AdaLN-Zero conditioning, optional Cross-Attention,
/// SwiGLU/GELU FFN, full Layer 3 [`PortModule`] SPI, and [`ParamOverlay`] propagation.
pub struct ConditionedDiTBlock {
    pub d_model: usize,
    pub d_cond: usize,
    pub norm_eps: f32,
    /// Unit affine buffers (`gamma=1, beta=0`) for elementwise-affine-free AdaLN LayerNorm.
    norm_gamma: DenseTensor,
    norm_beta: DenseTensor,
    /// AdaLN-Zero modulation projection: `SiLU(cond) -> [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]` (`6 * d_model`).
    /// Zero-initialized by default so the block starts as exact identity (`y == x`).
    pub ada_ln_proj: Linear,
    pub self_attn: UniversalAttention,
    pub cross_attn: Option<UniversalAttention>,
    pub mlp_gate: Option<Linear>,
    pub mlp_up: Linear,
    pub mlp_down: Linear,
    in_ports: [&'static str; 2],
    out_ports: [&'static str; 1],
}

impl ConditionedDiTBlock {
    pub fn new(
        ctx: &ComputeContext,
        cfg: &ConditionedDiTConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0 || cfg.d_cond == 0 || cfg.n_heads == 0 || cfg.d_ff == 0 {
            return Err(ComputeError::InvalidArgument(
                "ConditionedDiTBlock dimensions must be > 0",
            ));
        }
        let norm_gamma =
            DenseTensor::from_f32_slice(ctx, &[cfg.d_model as i64], &vec![1.0f32; cfg.d_model])?;
        let norm_beta = DenseTensor::zeros_f32(ctx, &[cfg.d_model as i64])?;

        // AdaLN-Zero: strictly zero-initialized weight & bias so initial residual gates = 0.
        let ada_ln_proj = Linear {
            weight: DenseTensor::zeros_f32(ctx, &[(6 * cfg.d_model) as i64, cfg.d_cond as i64])?,
            bias: Some(DenseTensor::zeros_f32(ctx, &[(6 * cfg.d_model) as i64])?),
            in_features: cfg.d_cond,
            out_features: 6 * cfg.d_model,
        };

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

        let cross_attn = if let Some(kv_dim) = cfg.cross_attn_kv_dim {
            let mut xcfg =
                UniversalAttentionConfig::cross_attention(cfg.d_model, kv_dim, cfg.n_heads, cfg.n_kv_heads);
            xcfg.qk_norm = cfg.qk_norm;
            xcfg.qk_norm_eps = cfg.norm_eps;
            Some(UniversalAttention::new_gqa(ctx, &xcfg, rng)?)
        } else {
            None
        };

        let mlp_gate = if cfg.use_swiglu {
            Some(Linear::new(ctx, cfg.d_model, cfg.d_ff, rng)?)
        } else {
            None
        };
        let mlp_up = Linear::new_with_bias(ctx, cfg.d_model, cfg.d_ff, rng)?;
        let mlp_down = Linear::new_with_bias(ctx, cfg.d_ff, cfg.d_model, rng)?;

        Ok(Self {
            d_model: cfg.d_model,
            d_cond: cfg.d_cond,
            norm_eps: cfg.norm_eps,
            norm_gamma,
            norm_beta,
            ada_ln_proj,
            self_attn,
            cross_attn,
            mlp_gate,
            mlp_up,
            mlp_down,
            in_ports: [TensorPacket::PORT_HIDDEN, TensorPacket::PORT_COND],
            out_ports: [TensorPacket::PORT_OUTPUT],
        })
    }

    /// Initializes `ada_ln_proj` with non-zero deterministic weights (useful when testing active
    /// modulation without a training loop).
    pub fn randomize_adaln_for_test(
        &mut self,
        ctx: &ComputeContext,
        rng: &mut SplitMix64,
    ) -> ComputeResult<()> {
        self.ada_ln_proj = Linear::new_with_bias(ctx, self.d_cond, 6 * self.d_model, rng)?;
        Ok(())
    }

    fn bare_layernorm(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        let (y, _, _) = layernorm(ctx, x, &self.norm_gamma, &self.norm_beta, self.norm_eps)?;
        Ok(y)
    }

    /// Forward pass with explicit `hidden: [B, S, D]`, `cond: [B, D_cond]` (or `[B, 1, D_cond]`),
    /// optional `encoder_kv`, `mask`, `position_ids`, and `ParamOverlay`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dit_with_overlay(
        &self,
        ctx: &ComputeContext,
        hidden: &DenseTensor,
        cond: &DenseTensor,
        encoder_kv: Option<&DenseTensor>,
        mask: Option<&DenseTensor>,
        position_ids: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let hd = hidden.dims();
        if hidden.rank() != 3 || hd[2] != self.d_model {
            return Err(ComputeError::InvalidArgument(
                "ConditionedDiTBlock expects 3D [B, S, d_model] hidden input",
            ));
        }
        let b = hd[0];
        let cond_2d = match &cond.dims()[..cond.rank()] {
            [cb, cd] if *cb == b && *cd == self.d_cond => cond.clone(),
            [cb, 1, cd] if *cb == b && *cd == self.d_cond => {
                cond.reshape(&[b as i64, self.d_cond as i64])?
            }
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "ConditionedDiTBlock cond must be [B, d_cond] or [B, 1, d_cond]",
                ))
            }
        };

        // 1. AdaLN-Zero modulation: 6 chunks of [B, 1, D]
        let cond_act = activation(ctx, &cond_2d, ActivationOp::Silu)?;
        let mods = self.ada_ln_proj.forward_infer_with_overlay(
            ctx,
            &cond_act,
            &join_param_path(prefix, "ada_ln_proj"),
            overlay,
        )?;
        let d = self.d_model;
        let chunk = |i: usize| -> ComputeResult<DenseTensor> {
            let s = slice_dim(ctx, &mods, 1, i * d, (i + 1) * d)?;
            s.reshape(&[b as i64, 1, d as i64])
        };
        let shift_msa = chunk(0)?;
        let scale_msa = chunk(1)?;
        let gate_msa = chunk(2)?;
        let shift_mlp = chunk(3)?;
        let scale_mlp = chunk(4)?;
        let gate_mlp = chunk(5)?;

        // 2. Modulated Self-Attention + gated residual
        let h_norm1 = self.bare_layernorm(ctx, hidden)?;
        let h_mod1 = modulate_adaln(ctx, &h_norm1, &scale_msa, &shift_msa)?;
        let attn_out = self.self_attn.forward_attention_with_overlay(
            ctx,
            &h_mod1,
            None,
            mask,
            position_ids,
            &join_param_path(prefix, "self_attn"),
            overlay,
        )?;
        let mut h = gated_residual(ctx, hidden, &gate_msa, &attn_out)?;

        // 3. Optional Cross-Attention (e.g. text/VLM conditioning in SD3/PixArt/Pi0)
        if let (Some(xattn), Some(kv)) = (&self.cross_attn, encoder_kv) {
            let h_xnorm = self.bare_layernorm(ctx, &h)?;
            let x_out = xattn.forward_attention_with_overlay(
                ctx,
                &h_xnorm,
                Some(kv),
                None,
                None,
                &join_param_path(prefix, "cross_attn"),
                overlay,
            )?;
            h = add(ctx, &h, &x_out)?;
        }

        // 4. Modulated MLP (SwiGLU or GELU) + gated residual
        let h_norm2 = self.bare_layernorm(ctx, &h)?;
        let h_mod2 = modulate_adaln(ctx, &h_norm2, &scale_mlp, &shift_mlp)?;
        let mlp_hidden = if let Some(w_gate) = &self.mlp_gate {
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
}

impl Module for ConditionedDiTBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.ada_ln_proj.param_refs();
        v.extend(self.self_attn.param_refs());
        if let Some(xa) = &self.cross_attn {
            v.extend(xa.param_refs());
        }
        if let Some(g) = &self.mlp_gate {
            v.extend(g.param_refs());
        }
        v.extend(self.mlp_up.param_refs());
        v.extend(self.mlp_down.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.ada_ln_proj.param_muts();
        v.extend(self.self_attn.param_muts());
        if let Some(xa) = &mut self.cross_attn {
            v.extend(xa.param_muts());
        }
        if let Some(g) = &mut self.mlp_gate {
            v.extend(g.param_muts());
        }
        v.extend(self.mlp_up.param_muts());
        v.extend(self.mlp_down.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self
            .ada_ln_proj
            .named_parameters(&join_param_path(prefix, "ada_ln_proj"));
        v.extend(
            self.self_attn
                .named_parameters(&join_param_path(prefix, "self_attn")),
        );
        if let Some(xa) = &self.cross_attn {
            v.extend(xa.named_parameters(&join_param_path(prefix, "cross_attn")));
        }
        if let Some(g) = &self.mlp_gate {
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

impl PortModule for ConditionedDiTBlock {
    fn input_ports(&self) -> &[&'static str] {
        &self.in_ports
    }

    fn output_ports(&self) -> &[&'static str] {
        &self.out_ports
    }

    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        self.forward_ports_with_overlay(ctx, inputs, "", &NoopParamOverlay)
    }

    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let hidden = inputs
            .get(TensorPacket::PORT_HIDDEN)
            .or_else(|| inputs.get(TensorPacket::PORT_LATENT))
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "ConditionedDiTBlock requires 'hidden', 'latent', or 'input' port",
            ))?;
        let cond = inputs
            .get(TensorPacket::PORT_COND)
            .or_else(|| inputs.get(TensorPacket::PORT_TIMESTEP))
            .ok_or(ComputeError::InvalidArgument(
                "ConditionedDiTBlock requires 'cond' or 'timestep' port",
            ))?;
        let enc_kv = inputs.get(TensorPacket::PORT_ENCODER_KV);
        let mask = inputs.get(TensorPacket::PORT_MASK);
        let pos_ids = inputs.get(TensorPacket::PORT_POSITION_IDS);
        let y = self.forward_dit_with_overlay(
            ctx, hidden, cond, enc_kv, mask, pos_ids, prefix, overlay,
        )?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}
