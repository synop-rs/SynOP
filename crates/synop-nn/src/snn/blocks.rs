use synop_compute::{
    add, lif_step_ex, scale_inplace_f32, AelifParams, ComputeContext, ComputeError, ComputeResult,
    DenseTensor, SpikeResetMode, SurrogateGradKind,
};

use crate::layers::{Linear, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};
use super::neurons::AelifNeuron;

// ============================================================================
// 6. Spikformer Block (Zero-Softmax Spike-Driven Self-Attention, PortModule)
// ============================================================================

/// Configuration for [`SpikformerBlock`] (Zhou et al. ICLR 2023).
#[derive(Debug, Clone)]
pub struct SpikformerConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub ffn_hidden: usize,
    pub num_timesteps: usize,
    pub beta: f32,
    pub threshold: f32,
}

/// Spike-Driven Self-Attention Transformer block:
/// projects Q/K/V -> LIF binary spikes -> linear-complexity zero-softmax SSA
/// `attn = LIF((Q @ (K^T @ V)) * scale)` -> residual + spiking FFN.
pub struct SpikformerBlock {
    pub cfg: SpikformerConfig,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl SpikformerBlock {
    pub fn new(ctx: &ComputeContext, cfg: SpikformerConfig, rng: &mut SplitMix64) -> ComputeResult<Self> {
        if cfg.hidden_size == 0 || cfg.num_heads == 0 || cfg.hidden_size % cfg.num_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "SpikformerBlock: hidden_size must be divisible by num_heads",
            ));
        }
        let d = cfg.hidden_size;
        Ok(Self {
            q_proj: Linear::new_with_bias(ctx, d, d, rng)?,
            k_proj: Linear::new_with_bias(ctx, d, d, rng)?,
            v_proj: Linear::new_with_bias(ctx, d, d, rng)?,
            o_proj: Linear::new_with_bias(ctx, d, d, rng)?,
            fc1: Linear::new_with_bias(ctx, d, cfg.ffn_hidden, rng)?,
            fc2: Linear::new_with_bias(ctx, cfg.ffn_hidden, d, rng)?,
            cfg,
        })
    }

    pub fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_infer_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    /// Runs `num_timesteps` spiking steps with live [`ParamOverlay`] and device-resident residuals.
    pub fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let r = x.rank();
        let dims = x.dims();
        if r != 2 || dims[1] != self.cfg.hidden_size {
            return Err(ComputeError::InvalidArgument(
                "SpikformerBlock::forward_infer: expected 2D [seq_len, hidden_size]",
            ));
        }
        let seq = dims[0];
        let d = self.cfg.hidden_size;
        let h = self.cfg.num_heads;
        let hd = d / h;
        let t_steps = self.cfg.num_timesteps.max(1);
        let scale = 1.0 / ((seq * hd) as f32).sqrt();

        let q_lin = self.q_proj.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "q_proj"),
            overlay,
        )?;
        let k_lin = self.k_proj.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "k_proj"),
            overlay,
        )?;
        let v_lin = self.v_proj.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "v_proj"),
            overlay,
        )?;

        let mut vq = DenseTensor::zeros_f32(ctx, &[seq as i64, d as i64])?;
        let mut vk = DenseTensor::zeros_f32(ctx, &[seq as i64, d as i64])?;
        let mut vv = DenseTensor::zeros_f32(ctx, &[seq as i64, d as i64])?;
        let mut va = DenseTensor::zeros_f32(ctx, &[seq as i64, d as i64])?;
        let mut vf = DenseTensor::zeros_f32(ctx, &[seq as i64, self.cfg.ffn_hidden as i64])?;

        let beta = [self.cfg.beta];
        let th = [self.cfg.threshold];
        let mut acc_out = DenseTensor::zeros_f32(ctx, &[seq as i64, d as i64])?;

        for _ in 0..t_steps {
            let (sq, vq_n, _) = lif_step_ex(ctx, &q_lin, &vq, &beta, &th, SpikeResetMode::SubtractSoft)?;
            let (sk, vk_n, _) = lif_step_ex(ctx, &k_lin, &vk, &beta, &th, SpikeResetMode::SubtractSoft)?;
            let (sv, vv_n, _) = lif_step_ex(ctx, &v_lin, &vv, &beta, &th, SpikeResetMode::SubtractSoft)?;
            vq = vq_n;
            vk = vk_n;
            vv = vv_n;

            let sq_h = sq.to_vec::<f32>(ctx)?;
            let sk_h = sk.to_vec::<f32>(ctx)?;
            let sv_h = sv.to_vec::<f32>(ctx)?;

            // Zero-softmax O(S * hd^2) Spike-Driven Self-Attention: Q_s @ (K_s^T @ V_s) * scale
            let mut ssa = vec![0.0f32; seq * d];
            for head in 0..h {
                let off = head * hd;
                let mut kv = vec![0.0f32; hd * hd];
                for s in 0..seq {
                    let k_row = &sk_h[s * d + off..s * d + off + hd];
                    let v_row = &sv_h[s * d + off..s * d + off + hd];
                    for i in 0..hd {
                        if k_row[i] > 0.5 {
                            for j in 0..hd {
                                kv[i * hd + j] += v_row[j];
                            }
                        }
                    }
                }
                for s in 0..seq {
                    let q_row = &sq_h[s * d + off..s * d + off + hd];
                    let dst = &mut ssa[s * d + off..s * d + off + hd];
                    for i in 0..hd {
                        if q_row[i] > 0.5 {
                            for j in 0..hd {
                                dst[j] += kv[i * hd + j] * scale;
                            }
                        }
                    }
                }
            }
            let ssa_t = DenseTensor::from_f32_slice(ctx, &[seq as i64, d as i64], &ssa)?;
            let (sa, va_n, _) = lif_step_ex(ctx, &ssa_t, &va, &beta, &th, SpikeResetMode::SubtractSoft)?;
            va = va_n;
            let attn_out = self.o_proj.forward_infer_with_overlay(
                ctx,
                &sa,
                &join_param_path(prefix, "o_proj"),
                overlay,
            )?;

            let h1_t = add(ctx, x, &attn_out)?;
            let f1 = self.fc1.forward_infer_with_overlay(
                ctx,
                &h1_t,
                &join_param_path(prefix, "fc1"),
                overlay,
            )?;
            let (sf, vf_n, _) = lif_step_ex(ctx, &f1, &vf, &beta, &th, SpikeResetMode::SubtractSoft)?;
            vf = vf_n;
            let f2 = self.fc2.forward_infer_with_overlay(
                ctx,
                &sf,
                &join_param_path(prefix, "fc2"),
                overlay,
            )?;
            let step_out = add(ctx, &h1_t, &f2)?;
            acc_out = add(ctx, &acc_out, &step_out)?;
        }

        scale_inplace_f32(ctx, &mut acc_out, 1.0 / (t_steps as f32))?;
        Ok(acc_out)
    }
}

impl Module for SpikformerBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = Vec::new();
        p.extend(self.q_proj.param_refs());
        p.extend(self.k_proj.param_refs());
        p.extend(self.v_proj.param_refs());
        p.extend(self.o_proj.param_refs());
        p.extend(self.fc1.param_refs());
        p.extend(self.fc2.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = Vec::new();
        p.extend(self.q_proj.param_muts());
        p.extend(self.k_proj.param_muts());
        p.extend(self.v_proj.param_muts());
        p.extend(self.o_proj.param_muts());
        p.extend(self.fc1.param_muts());
        p.extend(self.fc2.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = Vec::new();
        p.extend(self.q_proj.named_parameters(&join_param_path(prefix, "q_proj")));
        p.extend(self.k_proj.named_parameters(&join_param_path(prefix, "k_proj")));
        p.extend(self.v_proj.named_parameters(&join_param_path(prefix, "v_proj")));
        p.extend(self.o_proj.named_parameters(&join_param_path(prefix, "o_proj")));
        p.extend(self.fc1.named_parameters(&join_param_path(prefix, "fc1")));
        p.extend(self.fc2.named_parameters(&join_param_path(prefix, "fc2")));
        p
    }
}

impl PortModule for SpikformerBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }
    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }
    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let y = self.forward_infer(ctx, x)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let y = self.forward_infer_with_overlay(ctx, x, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}

/// Complete AELIF residual neuromorphic block (`PortModule`) for L4 `AelifNeuromorphicRecipe`.
pub struct AelifSpikingBlock {
    pub hidden_dim: usize,
    pub time_steps: usize,
    pub fc1: Linear,
    pub neuron: AelifNeuron,
    pub fc2: Linear,
}

impl AelifSpikingBlock {
    pub fn new(
        ctx: &ComputeContext,
        hidden_dim: usize,
        time_steps: usize,
        params: AelifParams,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            hidden_dim,
            time_steps: time_steps.max(1),
            fc1: Linear::new_with_bias(ctx, hidden_dim, hidden_dim, rng)?,
            neuron: AelifNeuron::new(ctx, hidden_dim, params, SurrogateGradKind::Atan, 2.0)?,
            fc2: Linear::new_with_bias(ctx, hidden_dim, hidden_dim, rng)?,
        })
    }

    pub fn forward_infer(&self, ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
        self.forward_infer_with_overlay(ctx, x, "", &NoopParamOverlay)
    }

    /// 100% device-resident AELIF forward pass with live [`ParamOverlay`] support (zero host `.to_vec` bounces).
    pub fn forward_infer_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let d = x.dims();
        let rows = if x.rank() == 2 { d[0] } else { x.numel() / self.hidden_dim };
        let sh2 = [rows as i64, self.hidden_dim as i64];
        let x2d = x.reshape(&sh2)?;
        let drive = self.fc1.forward_infer_with_overlay(
            ctx,
            &x2d,
            &join_param_path(prefix, "fc1"),
            overlay,
        )?;
        let mut v = DenseTensor::from_f32_slice(
            ctx,
            &sh2,
            &vec![self.neuron.params.e_leak; rows * self.hidden_dim],
        )?;
        let mut w = DenseTensor::zeros_f32(ctx, &sh2)?;
        let mut rate = DenseTensor::zeros_f32(ctx, &sh2)?;

        for _ in 0..self.time_steps {
            let (s, vn, wn, _) = self.neuron.step(ctx, &drive, &v, &w)?;
            rate = add(ctx, &rate, &s)?;
            v = vn;
            w = wn;
        }
        scale_inplace_f32(ctx, &mut rate, 1.0 / (self.time_steps as f32))?;
        let proj = self.fc2.forward_infer_with_overlay(
            ctx,
            &rate,
            &join_param_path(prefix, "fc2"),
            overlay,
        )?;
        let out2d = add(ctx, &x2d, &proj)?;
        let i64_d: Vec<i64> = x.dims()[..x.rank()].iter().map(|&v| v as i64).collect();
        out2d.reshape(&i64_d)
    }
}

impl Module for AelifSpikingBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = Vec::new();
        p.extend(self.fc1.param_refs());
        p.extend(self.neuron.param_refs());
        p.extend(self.fc2.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = Vec::new();
        p.extend(self.fc1.param_muts());
        p.extend(self.neuron.param_muts());
        p.extend(self.fc2.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = Vec::new();
        p.extend(self.fc1.named_parameters(&join_param_path(prefix, "fc1")));
        p.extend(self.neuron.named_parameters(&join_param_path(prefix, "neuron")));
        p.extend(self.fc2.named_parameters(&join_param_path(prefix, "fc2")));
        p
    }
}

impl PortModule for AelifSpikingBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }
    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }
    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let y = self.forward_infer(ctx, x)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let y = self.forward_infer_with_overlay(ctx, x, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}
