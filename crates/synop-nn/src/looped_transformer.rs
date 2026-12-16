//! Track B1 — Looped Transformer Architecture (`LoopedTransformerBlock`: Inkling Mini, Ouro,
//! Huginn-3.5B, Universal Transformer / Adaptive-Depth Latent Reasoning):
//! - Weight-tied recurrent depth: `prelude -> K × shared HybridSequenceBlock(Arc<dyn SequenceMixer>) -> coda`
//!   ($O(1)$ parameter footprint independent of reasoning depth $K$!)
//! - Supports ANY class-equivalent `SequenceMixer` inside the loop (Softmax GQA/MLA,
//!   LinearAttention KDA/GDN/GDN-2, or SSM `SsmBlock`)!
//! - Input anchoring (`None` / `Additive: h_k + x_0` / `Gated: Huginn/Ouro adapter`) +
//!   sinusoidal loop-step embedding $e_k$
//! - Adaptive Computation Time (ACT) early-exit Halting Gate (`halting_threshold`) returning
//!   weighted latent state + exact `PORT_LOOP_STEPS` telemetry, with full `PortModule` + `ParamOverlay`!

use std::sync::Arc;

use synop_compute::{
    activation, add, binary_broadcast, mean_dim, ActivationOp, BinaryBroadcastOp, ComputeContext,
    ComputeError, ComputeResult, DenseTensor,
};

use crate::diffusion_flow::NoiseFlowScheduler;
use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::linear_attn::{HybridSequenceBlock, SequenceMixer};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

/// How the initial prelude representation `x_0` is re-injected into each loop step `k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputInjectionMode {
    /// Pure recurrent residual: `h_in = h_k`.
    None,
    /// Inkling Mini / Universal Transformer anchored injection: `h_in = h_k + x_0`.
    Additive,
    /// Huginn-3.5B / Ouro gated adapter: `g = sigmoid(W_g h_k)`, `h_in = g * h_k + (1 - g) * x_0`.
    Gated,
}

/// Configuration for [`LoopedTransformerBlock`].
#[derive(Clone, Copy, Debug)]
pub struct LoopedTransformerConfig {
    pub d_model: usize,
    pub d_ff: usize,
    /// Minimum recurrent iterations executed before early-exit halting is allowed (`>= 1`).
    pub min_loops: usize,
    /// Maximum recurrent iterations (`>= min_loops`, e.g., 4..=32 for Inkling Mini / Ouro / Huginn).
    pub max_loops: usize,
    pub input_injection: InputInjectionMode,
    /// Add sinusoidal loop-step embedding `e_k` at each iteration `k`.
    pub use_step_embedding: bool,
    /// Optional Adaptive Computation Time (ACT) cumulative halting threshold in `(0, 1]`
    /// (e.g. `Some(0.9)`). When `None`, always executes exactly `max_loops` iterations.
    pub halting_threshold: Option<f32>,
    pub norm_eps: f32,
}

impl LoopedTransformerConfig {
    pub fn inkling_mini(d_model: usize, d_ff: usize, max_loops: usize) -> Self {
        Self {
            d_model,
            d_ff,
            min_loops: 1,
            max_loops: max_loops.max(1),
            input_injection: InputInjectionMode::Additive,
            use_step_embedding: true,
            halting_threshold: Some(0.92),
            norm_eps: 1e-6,
        }
    }

    pub fn huginn_gated(d_model: usize, d_ff: usize, max_loops: usize) -> Self {
        Self {
            d_model,
            d_ff,
            min_loops: 1,
            max_loops: max_loops.max(1),
            input_injection: InputInjectionMode::Gated,
            use_step_embedding: true,
            halting_threshold: None,
            norm_eps: 1e-6,
        }
    }
}

/// Weight-Tied Looped Transformer Core implementing Layer 3 [`Module`] + [`PortModule`] with
/// adaptive early-exit depth and full [`ParamOverlay`] propagation.
pub struct LoopedTransformerBlock {
    pub cfg: LoopedTransformerConfig,
    pub prelude_proj: Linear,
    /// Weight-tied recurrent block(s) executed `k = 0..K` times (reusing exact same parameters!).
    pub recurrent_body: Vec<HybridSequenceBlock>,
    /// Optional gating projection for `InputInjectionMode::Gated` (`h_k -> gate in (0,1)`).
    pub injection_gate: Option<Linear>,
    /// Optional ACT early-exit scalar halting gate (`mean_pool(h_k) -> logit -> sigmoid`).
    pub halting_gate: Option<Linear>,
    pub coda_norm: RmsNorm,
    in_ports: [&'static str; 1],
    out_ports: [&'static str; 2],
}

impl LoopedTransformerBlock {
    pub const PORT_LOOP_STEPS: &'static str = "loop_steps";

    /// Creates a [`LoopedTransformerBlock`] wrapping one or more class-equivalent
    /// `Arc<dyn SequenceMixer>`s (`UniversalAttention`, `LinearAttention` KDA/GDN/GDN-2, or `SsmBlock`)
    /// as the weight-tied recurrent reasoning core!
    pub fn new(
        ctx: &ComputeContext,
        cfg: LoopedTransformerConfig,
        mixers: Vec<Arc<dyn SequenceMixer>>,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if cfg.d_model == 0 || cfg.max_loops == 0 || cfg.min_loops == 0 || cfg.min_loops > cfg.max_loops {
            return Err(ComputeError::InvalidArgument(
                "LoopedTransformerConfig requires d_model > 0 and 1 <= min_loops <= max_loops",
            ));
        }
        if mixers.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "LoopedTransformerBlock requires >= 1 SequenceMixer in recurrent_body",
            ));
        }
        let prelude_proj = Linear::new_with_bias(ctx, cfg.d_model, cfg.d_model, rng)?;
        let mut recurrent_body = Vec::with_capacity(mixers.len());
        for m in mixers {
            recurrent_body.push(HybridSequenceBlock::new(
                ctx,
                m,
                cfg.d_ff,
                cfg.norm_eps,
                rng,
            )?);
        }
        let injection_gate = if cfg.input_injection == InputInjectionMode::Gated {
            Some(Linear::new_with_bias(ctx, cfg.d_model, cfg.d_model, rng)?)
        } else {
            None
        };
        let halting_gate = if cfg.halting_threshold.is_some() {
            Some(Linear::new_with_bias(ctx, cfg.d_model, 1, rng)?)
        } else {
            None
        };
        let coda_norm = RmsNorm::new(ctx, cfg.d_model, cfg.norm_eps)?;

        Ok(Self {
            cfg,
            prelude_proj,
            recurrent_body,
            injection_gate,
            halting_gate,
            coda_norm,
            in_ports: [TensorPacket::PORT_HIDDEN],
            out_ports: [TensorPacket::PORT_OUTPUT, Self::PORT_LOOP_STEPS],
        })
    }

    /// Executes the weight-tied loop up to `override_max_loops.unwrap_or(self.cfg.max_loops)`
    /// iterations, returning `(output: [B, S, D], loops_executed: usize)`.
    pub fn forward_looped_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        override_max_loops: Option<usize>,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<(DenseTensor, usize)> {
        let x_raw = inputs
            .get(TensorPacket::PORT_HIDDEN)
            .or_else(|| inputs.get(TensorPacket::PORT_INPUT))
            .ok_or(ComputeError::InvalidArgument(
                "LoopedTransformerBlock requires 'hidden' or 'input' port",
            ))?;
        if x_raw.rank() != 3 || x_raw.dims()[2] != self.cfg.d_model {
            return Err(ComputeError::InvalidArgument(
                "LoopedTransformerBlock expects 3D [B, S, d_model] input",
            ));
        }
        let b = x_raw.dims()[0];
        let s = x_raw.dims()[1];
        let d = self.cfg.d_model;
        let max_k = override_max_loops.unwrap_or(self.cfg.max_loops).max(1);
        let min_k = self.cfg.min_loops.min(max_k);

        // Prelude encoding x_0
        let x0 = self.prelude_proj.forward_infer_with_overlay(
            ctx,
            x_raw,
            &join_param_path(prefix, "prelude_proj"),
            overlay,
        )?;
        let mut h = x0.clone();
        let mut acc_out = DenseTensor::zeros_f32(ctx, &[b as i64, s as i64, d as i64])?;
        let mut cum_halt = 0.0f32;
        let mut loops_executed = 0usize;

        for k in 0..max_k {
            // 1. Input anchoring (`None` / `Additive` / `Gated`)
            let mut h_in = match self.cfg.input_injection {
                InputInjectionMode::None => h.clone(),
                InputInjectionMode::Additive => {
                    if k == 0 {
                        h.clone()
                    } else {
                        add(ctx, &h, &x0)?
                    }
                }
                InputInjectionMode::Gated => {
                    if k == 0 {
                        h.clone()
                    } else {
                        let g_raw = self
                            .injection_gate
                            .as_ref()
                            .ok_or(ComputeError::InvalidArgument(
                                "LoopedTransformerBlock Gated mode missing injection_gate",
                            ))?
                            .forward_infer_with_overlay(
                            ctx,
                            &h,
                            &join_param_path(prefix, "injection_gate"),
                            overlay,
                        )?;
                        let g = activation(ctx, &g_raw, ActivationOp::Sigmoid)?;
                        let one = DenseTensor::from_f32_slice(ctx, &[1], &[1.0f32])?;
                        let one_minus_g = binary_broadcast(ctx, &one, &g, BinaryBroadcastOp::Sub)?;
                        let part_h = binary_broadcast(ctx, &g, &h, BinaryBroadcastOp::Mul)?;
                        let part_x = binary_broadcast(ctx, &one_minus_g, &x0, BinaryBroadcastOp::Mul)?;
                        add(ctx, &part_h, &part_x)?
                    }
                }
            };

            // 2. Sinusoidal loop-step embedding e_k -> [1, 1, d_model]
            if self.cfg.use_step_embedding {
                let step_emb = NoiseFlowScheduler::sinusoidal_timestep_embedding(
                    ctx,
                    &[k as f32],
                    d,
                    1_000.0,
                )?
                .reshape(&[1, 1, d as i64])?;
                h_in = binary_broadcast(ctx, &h_in, &step_emb, BinaryBroadcastOp::Add)?;
            }

            // 3. Execute weight-tied recurrent body blocks
            for (bi, blk) in self.recurrent_body.iter().enumerate() {
                let mut pkt = inputs.clone();
                pkt.insert(TensorPacket::PORT_HIDDEN, h_in);
                let out_pkt = blk.forward_ports_with_overlay(
                    ctx,
                    &pkt,
                    &join_param_path(prefix, &format!("recurrent_body.{bi}")),
                    overlay,
                )?;
                h_in = out_pkt.require(TensorPacket::PORT_OUTPUT)?.clone();
            }
            h = h_in;
            loops_executed = k + 1;

            // 4. Optional ACT adaptive early-exit Halting Gate
            if let (Some(hgate), Some(thresh)) = (&self.halting_gate, self.cfg.halting_threshold) {
                let pooled = mean_dim(ctx, &h, 1, false)?; // [B, D]
                let logit = hgate.forward_infer_with_overlay(
                    ctx,
                    &pooled,
                    &join_param_path(prefix, "halting_gate"),
                    overlay,
                )?;
                let probs = activation(ctx, &logit, ActivationOp::Sigmoid)?.to_f32_vec(ctx)?;
                let p_k = probs.iter().sum::<f32>() / (probs.len().max(1) as f32);

                let is_last = (k + 1 == max_k) || ((k + 1 >= min_k) && (cum_halt + p_k >= thresh));
                let weight = if is_last { (1.0 - cum_halt).max(0.0) } else { p_k };
                let w_t = DenseTensor::from_f32_slice(ctx, &[1], &[weight])?;
                let weighted = binary_broadcast(ctx, &h, &w_t, BinaryBroadcastOp::Mul)?;
                acc_out = add(ctx, &acc_out, &weighted)?;
                cum_halt += weight;
                if is_last {
                    h = acc_out;
                    break;
                }
            }
        }

        // Coda RMSNorm
        let flat = h.reshape(&[(b * s) as i64, d as i64])?;
        let normed = self.coda_norm.forward_infer_with_overlay(
            ctx,
            &flat,
            &join_param_path(prefix, "coda_norm"),
            overlay,
        )?;
        let out = normed.reshape(&[b as i64, s as i64, d as i64])?;
        Ok((out, loops_executed))
    }
}

impl Module for LoopedTransformerBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut v = self.prelude_proj.param_refs();
        for blk in &self.recurrent_body {
            v.extend(blk.param_refs());
        }
        if let Some(ig) = &self.injection_gate {
            v.extend(ig.param_refs());
        }
        if let Some(hg) = &self.halting_gate {
            v.extend(hg.param_refs());
        }
        v.extend(self.coda_norm.param_refs());
        v
    }

    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut v = self.prelude_proj.param_muts();
        for blk in &mut self.recurrent_body {
            v.extend(blk.param_muts());
        }
        if let Some(ig) = &mut self.injection_gate {
            v.extend(ig.param_muts());
        }
        if let Some(hg) = &mut self.halting_gate {
            v.extend(hg.param_muts());
        }
        v.extend(self.coda_norm.param_muts());
        v
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut v = self
            .prelude_proj
            .named_parameters(&join_param_path(prefix, "prelude_proj"));
        for (bi, blk) in self.recurrent_body.iter().enumerate() {
            v.extend(blk.named_parameters(&join_param_path(
                prefix,
                &format!("recurrent_body.{bi}"),
            )));
        }
        if let Some(ig) = &self.injection_gate {
            v.extend(ig.named_parameters(&join_param_path(prefix, "injection_gate")));
        }
        if let Some(hg) = &self.halting_gate {
            v.extend(hg.named_parameters(&join_param_path(prefix, "halting_gate")));
        }
        v.extend(
            self.coda_norm
                .named_parameters(&join_param_path(prefix, "coda_norm")),
        );
        v
    }
}

impl PortModule for LoopedTransformerBlock {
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
        let (out, loops_executed) =
            self.forward_looped_with_overlay(ctx, inputs, None, prefix, overlay)?;
        let steps_t = DenseTensor::from_f32_slice(ctx, &[1], &[loops_executed as f32])?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, out)
            .with_port(Self::PORT_LOOP_STEPS, steps_t))
    }
}
