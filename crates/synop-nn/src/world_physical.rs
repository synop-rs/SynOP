//! Phase 2 World Model & Physical AI / VLA Robotics Building Blocks:
//! - [`ActionConditionedDynamics`]: Action-conditioned latent world transition block
//!   `(z_t, a_t[, cond/timestep]) -> (z_{t+1}[, reward_logit])` built on [`ConditionedDiTBlock`]
//!   with dedicated action MLP encoder, supporting Genie / Cosmos / DIAMOND / DreamerV3 / V-JEPA2-AC
//!   multi-step rollout with full Layer 3 `PortModule` SPI and `ParamOverlay` (LoRA) support.
//! - [`ContinuousActionHead`]: Physical AI / VLA continuous control action-chunk head
//!   (`DirectRegression` or `FlowVelocity` for RT-2 / OpenVLA / Octo / Pi0 / GR00T / ACT) with
//!   mandatory `GATE-07` FP32/FP64 precision guard, finite-value guard, per-DoF workspace bounds,
//!   and optional per-step slew-rate delta limiting against proprioceptive state (`PORT_PROPRIO`).

use synop_compute::{
    activation, add, mean_dim, ActivationOp, ComputeContext, ComputeError, ComputeResult,
    DenseTensor,
};
use synop_dtype::ScalarDType;

use crate::diffusion_flow::{ConditionedDiTBlock, ConditionedDiTConfig, NoiseFlowScheduler};
use crate::layers::{Linear, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

/// Configuration for [`ActionConditionedDynamics`].
#[derive(Clone, Copy, Debug)]
pub struct ActionConditionedDynamicsConfig {
    pub d_latent: usize,
    pub d_action: usize,
    pub d_cond: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    /// Optional scalar reward / continuation predictor head over pooled `z_{t+1}`.
    pub with_reward_head: bool,
    pub norm_eps: f32,
}

/// Action-Conditioned World Model Latent Dynamics Block:
/// encodes action `a_t` (`[B, D_action]` or `[B, H, D_action]` pooled across horizon),
/// optionally fuses external `cond`/`timestep`, modulates latent `z_t` (`[B, S, D_latent]`)
/// through an AdaLN-Zero [`ConditionedDiTBlock`], and outputs predicted next latent `z_{t+1}`
/// on both `PORT_LATENT` and `PORT_OUTPUT` (plus optional `"reward"` port).
pub struct ActionConditionedDynamics {
    pub d_latent: usize,
    pub d_action: usize,
    pub d_cond: usize,
    pub action_in: Linear,
    pub action_out: Linear,
    pub dit_block: ConditionedDiTBlock,
    pub reward_head: Option<Linear>,
    in_ports: [&'static str; 2],
    out_ports: Vec<&'static str>,
}

impl ActionConditionedDynamics {
    pub const PORT_REWARD: &'static str = "reward";

    pub fn new(
        ctx: &ComputeContext,
        cfg: &ActionConditionedDynamicsConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_latent == 0 || cfg.d_action == 0 || cfg.d_cond == 0 || cfg.n_heads == 0 {
            return Err(ComputeError::InvalidArgument(
                "ActionConditionedDynamics dimensions must be > 0",
            ));
        }
        let action_in = Linear::new_with_bias(ctx, cfg.d_action, cfg.d_cond, rng)?;
        let action_out = Linear::new_with_bias(ctx, cfg.d_cond, cfg.d_cond, rng)?;
        let mut dit_cfg =
            ConditionedDiTConfig::standard(cfg.d_latent, cfg.d_cond, cfg.n_heads, cfg.d_ff);
        dit_cfg.norm_eps = cfg.norm_eps;
        let dit_block = ConditionedDiTBlock::new(ctx, &dit_cfg, rng)?;
        let reward_head = if cfg.with_reward_head {
            Some(Linear::new_with_bias(ctx, cfg.d_latent, 1, rng)?)
        } else {
            None
        };
        let mut out_ports = vec![TensorPacket::PORT_LATENT, TensorPacket::PORT_OUTPUT];
        if reward_head.is_some() {
            out_ports.push(Self::PORT_REWARD);
        }
        Ok(Self {
            d_latent: cfg.d_latent,
            d_action: cfg.d_action,
            d_cond: cfg.d_cond,
            action_in,
            action_out,
            dit_block,
            reward_head,
            in_ports: [TensorPacket::PORT_LATENT, TensorPacket::PORT_ACTION],
            out_ports,
        })
    }

    /// Executes one world-model transition `(z_t, a_t[, extra_cond]) -> (z_{t+1}, Option<reward>)`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_dynamics_with_overlay(
        &self,
        ctx: &ComputeContext,
        latent: &DenseTensor,
        action: &DenseTensor,
        extra_cond: Option<&DenseTensor>,
        encoder_kv: Option<&DenseTensor>,
        position_ids: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, Option<DenseTensor>)> {
        let ld = latent.dims();
        if latent.rank() != 3 || ld[2] != self.d_latent {
            return Err(ComputeError::InvalidArgument(
                "ActionConditionedDynamics expects 3D [B, S, d_latent] latent",
            ));
        }
        let b = ld[0];

        // Collapse action [B, H, D_a] -> [B, D_a] via mean pooling if 3D; accept [B, D_a] directly.
        let action_2d = match &action.dims()[..action.rank()] {
            [ab, ad] if *ab == b && *ad == self.d_action => action.clone(),
            [ab, _h, ad] if *ab == b && *ad == self.d_action => mean_dim(ctx, action, 1, false)?,
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "ActionConditionedDynamics action must be [B, d_action] or [B, H, d_action]",
                ))
            }
        };

        let a1 = self.action_in.forward_infer_with_overlay(
            ctx,
            &action_2d,
            &join_param_path(prefix, "action_in"),
            overlay,
        )?;
        let a1_act = activation(ctx, &a1, ActivationOp::Silu)?;
        let mut cond = self.action_out.forward_infer_with_overlay(
            ctx,
            &a1_act,
            &join_param_path(prefix, "action_out"),
            overlay,
        )?;

        if let Some(ec) = extra_cond {
            let ec_2d = match &ec.dims()[..ec.rank()] {
                [eb, ed] if *eb == b && *ed == self.d_cond => ec.clone(),
                [eb, 1, ed] if *eb == b && *ed == self.d_cond => {
                    ec.reshape(&[b as i64, self.d_cond as i64])?
                }
                _ => {
                    return Err(ComputeError::InvalidArgument(
                        "ActionConditionedDynamics extra cond must be [B, d_cond] or [B, 1, d_cond]",
                    ))
                }
            };
            cond = add(ctx, &cond, &ec_2d)?;
        }

        let next_latent = self.dit_block.forward_dit_with_overlay(
            ctx,
            latent,
            &cond,
            encoder_kv,
            None,
            position_ids,
            &join_param_path(prefix, "dit_block"),
            overlay,
        )?;

        let reward = if let Some(rh) = &self.reward_head {
            let pooled = mean_dim(ctx, &next_latent, 1, false)?;
            Some(rh.forward_infer_with_overlay(
                ctx,
                &pooled,
                &join_param_path(prefix, "reward_head"),
                overlay,
            )?)
        } else {
            None
        };

        Ok((next_latent, reward))
    }
}

impl Module for ActionConditionedDynamics {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.action_in.param_refs();
        v.extend(self.action_out.param_refs());
        v.extend(self.dit_block.param_refs());
        if let Some(rh) = &self.reward_head {
            v.extend(rh.param_refs());
        }
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.action_in.param_muts();
        v.extend(self.action_out.param_muts());
        v.extend(self.dit_block.param_muts());
        if let Some(rh) = &mut self.reward_head {
            v.extend(rh.param_muts());
        }
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self
            .action_in
            .named_parameters(&join_param_path(prefix, "action_in"));
        v.extend(
            self.action_out
                .named_parameters(&join_param_path(prefix, "action_out")),
        );
        v.extend(
            self.dit_block
                .named_parameters(&join_param_path(prefix, "dit_block")),
        );
        if let Some(rh) = &self.reward_head {
            v.extend(rh.named_parameters(&join_param_path(prefix, "reward_head")));
        }
        v
    }
}

impl PortModule for ActionConditionedDynamics {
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
        let latent = inputs
            .get(TensorPacket::PORT_LATENT)
            .or_else(|| inputs.get(TensorPacket::PORT_HIDDEN))
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "ActionConditionedDynamics requires 'latent' (or 'hidden'/'input') port",
            ))?;
        let action = inputs.require(TensorPacket::PORT_ACTION)?;
        let extra_cond = inputs
            .get(TensorPacket::PORT_COND)
            .or_else(|| inputs.get(TensorPacket::PORT_TIMESTEP));
        let enc_kv = inputs.get(TensorPacket::PORT_ENCODER_KV);
        let pos_ids = inputs.get(TensorPacket::PORT_POSITION_IDS);

        let (next_latent, reward) = self.step_dynamics_with_overlay(
            ctx, latent, action, extra_cond, enc_kv, pos_ids, prefix, overlay,
        )?;
        let mut pkt = TensorPacket::single(TensorPacket::PORT_LATENT, next_latent.clone());
        pkt.insert(TensorPacket::PORT_OUTPUT, next_latent);
        if let Some(r) = reward {
            pkt.insert(Self::PORT_REWARD, r);
        }
        Ok(pkt)
    }
}

/// Operating mode for [`ContinuousActionHead`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionHeadMode {
    /// Direct continuous action chunk prediction (`[B, D_cond] -> [B, H, D_action]`, e.g. ACT/OpenVLA).
    DirectRegression,
    /// Flow-Matching / Diffusion action velocity prediction (`(x_t, t, cond) -> v_theta`, e.g. Pi0/GR00T).
    /// Safety clamping is applied on the final integrated action chunk via `denoise_action_chunk`.
    FlowVelocity,
}

/// Hardware physical safety envelope for continuous robot actuators (`GATE-07` compliant).
#[derive(Clone, Debug)]
pub struct ActionSafetyConfig {
    /// Per-DoF minimum actuator limits (length `action_dim`).
    pub min_bounds: Vec<f32>,
    /// Per-DoF maximum actuator limits (length `action_dim`).
    pub max_bounds: Vec<f32>,
    /// Optional per-step maximum delta magnitude (joint velocity / slew-rate limiter).
    pub max_delta_per_step: Option<Vec<f32>>,
    /// Reject any non-finite (`NaN`/`Inf`) output immediately before actuator emission.
    pub enforce_finite: bool,
}

impl ActionSafetyConfig {
    pub fn symmetric(action_dim: usize, limit: f32, max_delta: Option<f32>) -> ComputeResult<Self> {
        if action_dim == 0 || !limit.is_finite() || limit <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "ActionSafetyConfig requires action_dim > 0 and finite limit > 0",
            ));
        }
        let max_delta_per_step = match max_delta {
            Some(d) => {
                if !d.is_finite() || d <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "ActionSafetyConfig max_delta must be finite and > 0",
                    ));
                }
                Some(vec![d; action_dim])
            }
            None => None,
        };
        Ok(Self {
            min_bounds: vec![-limit; action_dim],
            max_bounds: vec![limit; action_dim],
            max_delta_per_step,
            enforce_finite: true,
        })
    }

    pub fn validate(&self, action_dim: usize) -> ComputeResult<()> {
        if self.min_bounds.len() != action_dim || self.max_bounds.len() != action_dim {
            return Err(ComputeError::InvalidArgument(
                "ActionSafetyConfig bounds length must match action_dim",
            ));
        }
        for i in 0..action_dim {
            if !self.min_bounds[i].is_finite()
                || !self.max_bounds[i].is_finite()
                || self.min_bounds[i] > self.max_bounds[i]
            {
                return Err(ComputeError::InvalidArgument(
                    "ActionSafetyConfig min_bounds[i] must be finite and <= max_bounds[i]",
                ));
            }
        }
        if let Some(ref md) = self.max_delta_per_step {
            if md.len() != action_dim || md.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(ComputeError::InvalidArgument(
                    "ActionSafetyConfig max_delta_per_step invalid",
                ));
            }
        }
        Ok(())
    }

    /// Applies finite check, optional slew-rate limiting relative to `prev_proprio` (`[B, action_dim]`)
    /// and across consecutive steps `h = 0..H`, and hard workspace bounds clamping on `[B, H, D]`.
    pub fn enforce_on_chunk(
        &self,
        ctx: &ComputeContext,
        raw_chunk: &DenseTensor,
        prev_proprio: Option<&DenseTensor>,
    ) -> ComputeResult<DenseTensor> {
        if !matches!(raw_chunk.dtype(), ScalarDType::F32 | ScalarDType::F64) {
            return Err(ComputeError::InvalidArgument(
                "GATE-07 violation: ContinuousActionHead output must be F32 or F64",
            ));
        }
        let dims = raw_chunk.dims();
        if raw_chunk.rank() != 3 {
            return Err(ComputeError::InvalidArgument(
                "ContinuousActionHead expects 3D [B, H, D_action] chunk",
            ));
        }
        let (b, horizon, d_act) = (dims[0], dims[1], dims[2]);
        self.validate(d_act)?;

        let mut vals = raw_chunk.to_f32_vec(ctx)?;
        if self.enforce_finite && vals.iter().any(|v| !v.is_finite()) {
            return Err(ComputeError::InvalidArgument(
                "ActionSafetyConfig rejected non-finite (NaN/Inf) action command",
            ));
        }

        let prev_vec = if let Some(p) = prev_proprio {
            let pd = p.dims();
            if p.rank() != 2 || pd[0] != b || pd[1] < d_act {
                return Err(ComputeError::InvalidArgument(
                    "prev_proprio must be [B, >= D_action]",
                ));
            }
            Some((pd[1], p.to_f32_vec(ctx)?))
        } else {
            None
        };

        for bi in 0..b {
            let mut prev_step: Option<Vec<f32>> = prev_vec.as_ref().map(|(stride, pv)| {
                let off = bi * stride;
                pv[off..off + d_act].to_vec()
            });
            for hi in 0..horizon {
                let base = (bi * horizon + hi) * d_act;
                for di in 0..d_act {
                    let mut v = vals[base + di];
                    if let (Some(ref md), Some(ref ps)) = (&self.max_delta_per_step, &prev_step) {
                        let lo = ps[di] - md[di];
                        let hi_lim = ps[di] + md[di];
                        v = v.clamp(lo, hi_lim);
                    }
                    v = v.clamp(self.min_bounds[di], self.max_bounds[di]);
                    vals[base + di] = v;
                }
                prev_step = Some(vals[base..base + d_act].to_vec());
            }
        }

        DenseTensor::from_f32_slice(ctx, &[b as i64, horizon as i64, d_act as i64], &vals)
    }
}

/// Physical AI / VLA Continuous Action-Chunk Head implementing Layer 3 [`Module`] + [`PortModule`]
/// with `GATE-07` FP32/FP64 safety enforcement, optional `FlowVelocity` denoising rollout via
/// [`NoiseFlowScheduler`], and full [`ParamOverlay`] (LoRA) support.
pub struct ContinuousActionHead {
    pub d_cond: usize,
    pub d_hidden: usize,
    pub horizon: usize,
    pub action_dim: usize,
    pub mode: ActionHeadMode,
    pub cond_proj: Linear,
    /// Used in `FlowVelocity` mode to project noisy action chunks `[B, H, D_action] -> [B, H, D_hidden]`.
    pub action_in_proj: Option<Linear>,
    /// Used in `FlowVelocity` mode to project timestep embedding `[B, D_hidden] -> [B, D_hidden]`.
    pub time_proj: Option<Linear>,
    pub fc1: Linear,
    pub fc2: Linear,
    pub safety: ActionSafetyConfig,
    in_ports: Vec<&'static str>,
    out_ports: [&'static str; 1],
}

impl ContinuousActionHead {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &ComputeContext,
        d_cond: usize,
        d_hidden: usize,
        horizon: usize,
        action_dim: usize,
        mode: ActionHeadMode,
        safety: ActionSafetyConfig,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if d_cond == 0 || d_hidden == 0 || horizon == 0 || action_dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "ContinuousActionHead dimensions must be > 0",
            ));
        }
        safety.validate(action_dim)?;

        let cond_proj = Linear::new_with_bias(ctx, d_cond, d_hidden, rng)?;
        let (action_in_proj, time_proj, fc1, fc2, in_ports) = match mode {
            ActionHeadMode::DirectRegression => (
                None,
                None,
                Linear::new_with_bias(ctx, d_hidden, d_hidden, rng)?,
                Linear::new_with_bias(ctx, d_hidden, horizon * action_dim, rng)?,
                vec![TensorPacket::PORT_COND],
            ),
            ActionHeadMode::FlowVelocity => (
                Some(Linear::new_with_bias(ctx, action_dim, d_hidden, rng)?),
                Some(Linear::new_with_bias(ctx, d_hidden, d_hidden, rng)?),
                Linear::new_with_bias(ctx, d_hidden, d_hidden, rng)?,
                Linear::new_with_bias(ctx, d_hidden, action_dim, rng)?,
                vec![
                    TensorPacket::PORT_ACTION,
                    TensorPacket::PORT_TIMESTEP,
                    TensorPacket::PORT_COND,
                ],
            ),
        };

        Ok(Self {
            d_cond,
            d_hidden,
            horizon,
            action_dim,
            mode,
            cond_proj,
            action_in_proj,
            time_proj,
            fc1,
            fc2,
            safety,
            in_ports,
            out_ports: [TensorPacket::PORT_OUTPUT],
        })
    }

    /// Evaluates one forward pass:
    /// - `DirectRegression`: outputs safety-clamped action chunk `[B, H, D_action]`.
    /// - `FlowVelocity`: outputs raw velocity field `v_theta: [B, H, D_action]` (unclamped velocity;
    ///   use [`Self::denoise_action_chunk`] for full multi-step integration + final safety clamp).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_action_with_overlay(
        &self,
        ctx: &ComputeContext,
        cond: &DenseTensor,
        noisy_action: Option<&DenseTensor>,
        timestep_emb: Option<&DenseTensor>,
        prev_proprio: Option<&DenseTensor>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let cond_2d = match &cond.dims()[..cond.rank()] {
            [b, dc] if *dc == self.d_cond => {
                let _ = b;
                cond.clone()
            }
            [_b, _s, dc] if *dc == self.d_cond => mean_dim(ctx, cond, 1, false)?,
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "ContinuousActionHead cond must be [B, d_cond] or [B, S, d_cond]",
                ))
            }
        };
        let b = cond_2d.dims()[0];
        let c_h = self.cond_proj.forward_infer_with_overlay(
            ctx,
            &cond_2d,
            &join_param_path(prefix, "cond_proj"),
            overlay,
        )?;

        match self.mode {
            ActionHeadMode::DirectRegression => {
                let h0 = activation(ctx, &c_h, ActivationOp::Silu)?;
                let h1 = self.fc1.forward_infer_with_overlay(
                    ctx,
                    &h0,
                    &join_param_path(prefix, "fc1"),
                    overlay,
                )?;
                let h1_act = activation(ctx, &h1, ActivationOp::Silu)?;
                let raw_flat = self.fc2.forward_infer_with_overlay(
                    ctx,
                    &h1_act,
                    &join_param_path(prefix, "fc2"),
                    overlay,
                )?;
                let raw_chunk = raw_flat.reshape(&[
                    b as i64,
                    self.horizon as i64,
                    self.action_dim as i64,
                ])?;
                self.safety.enforce_on_chunk(ctx, &raw_chunk, prev_proprio)
            }
            ActionHeadMode::FlowVelocity => {
                let x_t = noisy_action.ok_or(ComputeError::InvalidArgument(
                    "FlowVelocity mode requires 'action' (noisy chunk [B, H, D_action])",
                ))?;
                let t_emb = timestep_emb.ok_or(ComputeError::InvalidArgument(
                    "FlowVelocity mode requires 'timestep' embedding [B, d_hidden]",
                ))?;
                let a_proj =
                    self.action_in_proj
                        .as_ref()
                        .ok_or(ComputeError::InvalidArgument(
                            "FlowVelocity mode missing action_in_proj",
                        ))?;
                let t_proj = self.time_proj.as_ref().ok_or(ComputeError::InvalidArgument(
                    "FlowVelocity mode missing time_proj",
                ))?;

                let ax = a_proj.forward_infer_with_overlay(
                    ctx,
                    x_t,
                    &join_param_path(prefix, "action_in_proj"),
                    overlay,
                )?;
                let tx = t_proj.forward_infer_with_overlay(
                    ctx,
                    t_emb,
                    &join_param_path(prefix, "time_proj"),
                    overlay,
                )?;
                let cond_time = add(ctx, &c_h, &tx)?;
                let cond_time_3d = cond_time.reshape(&[b as i64, 1, self.d_hidden as i64])?;
                let fused = synop_compute::binary_broadcast(
                    ctx,
                    &ax,
                    &cond_time_3d,
                    synop_compute::BinaryBroadcastOp::Add,
                )?;
                let h0 = activation(ctx, &fused, ActivationOp::Silu)?;
                let h1 = self.fc1.forward_infer_with_overlay(
                    ctx,
                    &h0,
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
    }

    /// Runs a full `num_steps` Rectified Flow / Diffusion denoising loop starting from deterministic
    /// Layer 0 `Philox4x32` Gaussian noise and enforces [`ActionSafetyConfig`] on the final chunk!
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_action_chunk(
        &self,
        ctx: &ComputeContext,
        scheduler: &NoiseFlowScheduler,
        cond: &DenseTensor,
        prev_proprio: Option<&DenseTensor>,
        num_steps: usize,
        seed: u64,
        counter: u64,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        if self.mode != ActionHeadMode::FlowVelocity {
            return Err(ComputeError::InvalidArgument(
                "denoise_action_chunk requires ActionHeadMode::FlowVelocity",
            ));
        }
        let b = cond.dims()[0];
        let mut x_t = NoiseFlowScheduler::sample_gaussian(
            ctx,
            &[b as i64, self.horizon as i64, self.action_dim as i64],
            seed,
            counter,
        )?;
        let ts = scheduler.timesteps(num_steps)?;
        for w in ts.windows(2) {
            let (t_curr, t_next) = (w[0], w[1]);
            let t_batch = vec![t_curr; b];
            let t_emb = NoiseFlowScheduler::sinusoidal_timestep_embedding(
                ctx,
                &t_batch,
                self.d_hidden,
                10_000.0,
            )?;
            let v_pred = self.forward_action_with_overlay(
                ctx,
                cond,
                Some(&x_t),
                Some(&t_emb),
                None,
                prefix,
                overlay,
            )?;
            x_t = scheduler.step(ctx, &v_pred, t_curr, t_next, &x_t, None)?;
        }
        self.safety.enforce_on_chunk(ctx, &x_t, prev_proprio)
    }
}

impl Module for ContinuousActionHead {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.cond_proj.param_refs();
        if let Some(a) = &self.action_in_proj {
            v.extend(a.param_refs());
        }
        if let Some(t) = &self.time_proj {
            v.extend(t.param_refs());
        }
        v.extend(self.fc1.param_refs());
        v.extend(self.fc2.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.cond_proj.param_muts();
        if let Some(a) = &mut self.action_in_proj {
            v.extend(a.param_muts());
        }
        if let Some(t) = &mut self.time_proj {
            v.extend(t.param_muts());
        }
        v.extend(self.fc1.param_muts());
        v.extend(self.fc2.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self
            .cond_proj
            .named_parameters(&join_param_path(prefix, "cond_proj"));
        if let Some(a) = &self.action_in_proj {
            v.extend(a.named_parameters(&join_param_path(prefix, "action_in_proj")));
        }
        if let Some(t) = &self.time_proj {
            v.extend(t.named_parameters(&join_param_path(prefix, "time_proj")));
        }
        v.extend(self.fc1.named_parameters(&join_param_path(prefix, "fc1")));
        v.extend(self.fc2.named_parameters(&join_param_path(prefix, "fc2")));
        v
    }
}

impl PortModule for ContinuousActionHead {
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
        let cond = inputs
            .get(TensorPacket::PORT_COND)
            .or_else(|| inputs.get(TensorPacket::PORT_HIDDEN))
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "ContinuousActionHead requires 'cond', 'hidden', or 'input' port",
            ))?;
        let noisy_action = inputs.get(TensorPacket::PORT_ACTION);
        let t_emb = inputs.get(TensorPacket::PORT_TIMESTEP);
        let prev_proprio = inputs.get(TensorPacket::PORT_PROPRIO);
        let y = self.forward_action_with_overlay(
            ctx,
            cond,
            noisy_action,
            t_emb,
            prev_proprio,
            prefix,
            overlay,
        )?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}
