//! Full-Stack Spiking Neural Network (SNN) & Neuromorphic Learning Modules (`synop-nn::snn`).
//!
//! Built directly on L1 `synop-compute::special_domain_ops`:
//! - [`PlifNeuron`]: Parametric LIF with learnable per-neuron decay `beta = sigmoid(beta_logit)`,
//!   4 surrogate gradient families (`FastSigmoid`/`Atan`/`SuperSpike`/`Triangular`), Hard/Soft reset.
//! - [`AlifNeuron`]: Adaptive-threshold LIF (LSNN, Bellec et al. 2018) for long-horizon temporal memory.
//! - [`IzhikevichNeuron`]: Biological 2D ODE spiking model (RS / IB / CH / FS firing regimes).
//! - [`BitPackedSpikeLinear`]: Event-driven 32x-compressed `BitPacked1` add-only SpikeMatMul layer.
//! - [`EpropLinear`]: Biologically plausible 3-factor online learning (`O(1)` time memory, zero BPTT).
//! - [`StdpSynapse`]: Pair-based Spike-Timing-Dependent Plasticity (LTP/LTD with trace decay).
//! - [`SpikformerBlock`]: Zero-softmax Spike-Driven Self-Attention Transformer block (`PortModule`).

use synop_compute::{
    add, aelif_step, aelif_step_bwd, bitpacked_spike_matmul, eligibility_trace_update, lif_step_ex,
    lif_step_ex_bwd, pack_spikes_bitpacked1, scale_inplace_f32, AelifParams, ComputeContext,
    ComputeError, ComputeResult, DenseTensor, SpikeResetMode, SurrogateGradKind,
};

use crate::layers::{Linear, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ============================================================================
// 1. Parametric LIF (`PlifNeuron`) — Learnable Per-Neuron Membrane Decay
// ============================================================================

/// Parametric Leaky Integrate-and-Fire neuron with learnable `beta_logit` per neuron.
pub struct PlifNeuron {
    pub num_neurons: usize,
    pub beta_logit: DenseTensor,
    pub threshold: f32,
    pub surrogate: SurrogateGradKind,
    pub surrogate_alpha: f32,
    pub reset_mode: SpikeResetMode,
}

impl PlifNeuron {
    pub fn new(
        ctx: &ComputeContext,
        num_neurons: usize,
        init_beta: f32,
        threshold: f32,
        surrogate: SurrogateGradKind,
        surrogate_alpha: f32,
        reset_mode: SpikeResetMode,
    ) -> ComputeResult<Self> {
        let clamped = init_beta.clamp(1e-4, 1.0 - 1e-4);
        let logit = (clamped / (1.0 - clamped)).ln();
        let beta_logit =
            DenseTensor::from_f32_slice(ctx, &[num_neurons as i64], &vec![logit; num_neurons])?;
        Ok(Self {
            num_neurons,
            beta_logit,
            threshold,
            surrogate,
            surrogate_alpha,
            reset_mode,
        })
    }

    pub fn effective_betas(&self, ctx: &ComputeContext) -> ComputeResult<Vec<f32>> {
        let logits = self.beta_logit.to_vec::<f32>(ctx)?;
        Ok(logits.into_iter().map(sigmoid_f32).collect())
    }

    /// Runs a single timestep `(x, v_prev) -> (spikes, v_next, v_pre)`.
    pub fn step(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        v_prev: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
        let betas = self.effective_betas(ctx)?;
        lif_step_ex(ctx, x, v_prev, &betas, &[self.threshold], self.reset_mode)
    }

    /// Runs a full temporal unroll over `inputs: &[DenseTensor]` (`T` steps of `[B, N]`),
    /// returning `(spike_train, final_v, v_prev_hist, v_pre_hist)` for BPTT or rate readout.
    pub fn forward_sequence(
        &self,
        ctx: &ComputeContext,
        inputs: &[DenseTensor],
    ) -> ComputeResult<(Vec<DenseTensor>, DenseTensor, Vec<DenseTensor>, Vec<DenseTensor>)> {
        if inputs.is_empty() {
            return Err(ComputeError::InvalidArgument("PlifNeuron::forward_sequence: empty inputs"));
        }
        let r = inputs[0].rank();
        let d = inputs[0].dims();
        let i64_d: Vec<i64> = d[..r].iter().map(|&v| v as i64).collect();
        let mut v = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut spikes = Vec::with_capacity(inputs.len());
        let mut v_prevs = Vec::with_capacity(inputs.len());
        let mut v_pres = Vec::with_capacity(inputs.len());
        for x in inputs {
            let (s, vn, vp) = self.step(ctx, x, &v)?;
            v_prevs.push(v);
            v_pres.push(vp);
            spikes.push(s);
            v = vn;
        }
        Ok((spikes, v, v_prevs, v_pres))
    }

    /// BPTT backward across a sequence of `T` steps; returns `(d_inputs, d_beta_logit)`.
    pub fn backward_sequence(
        &self,
        ctx: &ComputeContext,
        d_spikes: &[DenseTensor],
        v_prevs: &[DenseTensor],
        v_pres: &[DenseTensor],
    ) -> ComputeResult<(Vec<DenseTensor>, Vec<f32>)> {
        let t_len = d_spikes.len();
        if t_len == 0 || v_prevs.len() != t_len || v_pres.len() != t_len {
            return Err(ComputeError::InvalidArgument("PlifNeuron::backward_sequence: length mismatch"));
        }
        let betas = self.effective_betas(ctx)?;
        let r = d_spikes[0].rank();
        let d = d_spikes[0].dims();
        let i64_d: Vec<i64> = d[..r].iter().map(|&v| v as i64).collect();
        let mut dv_next = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut d_inputs = Vec::with_capacity(t_len);
        let mut d_beta_total = vec![0.0f32; self.num_neurons];

        for t in (0..t_len).rev() {
            let (dx, dv_prev, db) = lif_step_ex_bwd(
                ctx,
                &d_spikes[t],
                &dv_next,
                &v_prevs[t],
                &v_pres[t],
                &betas,
                &[self.threshold],
                self.surrogate,
                self.surrogate_alpha,
                self.reset_mode,
            )?;
            for (acc, &g) in d_beta_total.iter_mut().zip(db.iter()) {
                *acc += g;
            }
            d_inputs.push(dx);
            dv_next = dv_prev;
        }
        d_inputs.reverse();
        // Chain rule through beta = sigmoid(beta_logit): d_logit = d_beta * beta * (1 - beta)
        for (i, g) in d_beta_total.iter_mut().enumerate() {
            let b = betas[i];
            *g *= b * (1.0 - b);
        }
        Ok((d_inputs, d_beta_total))
    }
}

impl Module for PlifNeuron {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.beta_logit]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.beta_logit]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![(join_param_path(prefix, "beta_logit"), &self.beta_logit)]
    }
}

// ============================================================================
// 2. Adaptive LIF (`AlifNeuron`, LSNN — Bellec et al. 2018)
// ============================================================================

/// Adaptive-threshold LIF neuron (`A_t = base_thresh + beta_adapt * a_t`, `a_{t+1} = rho * a_t + s_t`)
/// enabling working memory across hundreds of timesteps without explicit recurrent gates.
#[derive(Debug, Clone)]
pub struct AlifNeuron {
    pub beta_mem: f32,
    pub rho_adapt: f32,
    pub base_threshold: f32,
    pub beta_adapt: f32,
    pub reset_mode: SpikeResetMode,
}

impl AlifNeuron {
    pub const fn new(
        beta_mem: f32,
        rho_adapt: f32,
        base_threshold: f32,
        beta_adapt: f32,
        reset_mode: SpikeResetMode,
    ) -> Self {
        Self {
            beta_mem,
            rho_adapt,
            base_threshold,
            beta_adapt,
            reset_mode,
        }
    }

    /// Advances `(v_prev, a_prev)` by one timestep given current `x`, returning
    /// `(spikes, v_next, a_next, effective_threshold)`.
    pub fn step(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        v_prev: &DenseTensor,
        a_prev: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
        let r = x.rank();
        let dims = x.dims();
        let i64_d: Vec<i64> = dims[..r].iter().map(|&v| v as i64).collect();
        let xh = x.to_vec::<f32>(ctx)?;
        let vh = v_prev.to_vec::<f32>(ctx)?;
        let ah = a_prev.to_vec::<f32>(ctx)?;
        let n = xh.len();
        if vh.len() != n || ah.len() != n {
            return Err(ComputeError::InvalidArgument("AlifNeuron::step: state length mismatch"));
        }
        let mut s_out = vec![0.0f32; n];
        let mut v_out = vec![0.0f32; n];
        let mut a_out = vec![0.0f32; n];
        let mut th_out = vec![0.0f32; n];

        for i in 0..n {
            let th = self.base_threshold + self.beta_adapt * ah[i];
            let vp = self.beta_mem * vh[i] + xh[i];
            let s = if vp >= th { 1.0f32 } else { 0.0f32 };
            let vn = match self.reset_mode {
                SpikeResetMode::SubtractSoft => vp - s * th,
                SpikeResetMode::ZeroHard => vp * (1.0 - s),
            };
            s_out[i] = s;
            v_out[i] = vn;
            a_out[i] = self.rho_adapt * ah[i] + s;
            th_out[i] = th;
        }
        Ok((
            DenseTensor::from_f32_slice(ctx, &i64_d, &s_out)?,
            DenseTensor::from_f32_slice(ctx, &i64_d, &v_out)?,
            DenseTensor::from_f32_slice(ctx, &i64_d, &a_out)?,
            DenseTensor::from_f32_slice(ctx, &i64_d, &th_out)?,
        ))
    }
}

impl Module for AlifNeuron {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

// ============================================================================
// 3. Izhikevich Biological Spiking Neuron (RS / IB / CH / FS Presets)
// ============================================================================

/// Canonical Izhikevich (2003) 2D cortical spiking neuron model (two 0.5 ms Euler sub-steps per ms).
#[derive(Debug, Clone, Copy)]
pub struct IzhikevichNeuron {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub dt_ms: f32,
}

impl IzhikevichNeuron {
    /// Regular Spiking (excitatory cortical pyramidal neuron).
    pub const fn regular_spiking() -> Self {
        Self { a: 0.02, b: 0.2, c: -65.0, d: 8.0, dt_ms: 1.0 }
    }
    /// Intrinsically Bursting cortical neuron.
    pub const fn intrinsically_bursting() -> Self {
        Self { a: 0.02, b: 0.2, c: -55.0, d: 4.0, dt_ms: 1.0 }
    }
    /// Chattering high-frequency bursting neuron.
    pub const fn chattering() -> Self {
        Self { a: 0.02, b: 0.2, c: -50.0, d: 2.0, dt_ms: 1.0 }
    }
    /// Fast Spiking (inhibitory interneuron).
    pub const fn fast_spiking() -> Self {
        Self { a: 0.1, b: 0.2, c: -65.0, d: 2.0, dt_ms: 1.0 }
    }

    pub fn init_state(&self, n: usize) -> (Vec<f32>, Vec<f32>) {
        let v = vec![self.c; n];
        let u = vec![self.b * self.c; n];
        (v, u)
    }

    /// Advances `(v, u)` in-place given input current `i_ext` and returns binary spikes `{0.0, 1.0}`.
    pub fn step(&self, i_ext: &[f32], v: &mut [f32], u: &mut [f32]) -> ComputeResult<Vec<f32>> {
        let n = i_ext.len();
        if v.len() != n || u.len() != n {
            return Err(ComputeError::InvalidArgument("IzhikevichNeuron::step: length mismatch"));
        }
        let mut spikes = vec![0.0f32; n];
        let half_dt = 0.5 * self.dt_ms;
        for idx in 0..n {
            let mut vi = v[idx];
            let mut ui = u[idx];
            let cur = i_ext[idx];
            // Two half-steps for numerical stability as in Izhikevich (2003).
            vi += half_dt * (0.04 * vi * vi + 5.0 * vi + 140.0 - ui + cur);
            vi += half_dt * (0.04 * vi * vi + 5.0 * vi + 140.0 - ui + cur);
            ui += self.dt_ms * self.a * (self.b * vi - ui);
            if vi >= 30.0 {
                spikes[idx] = 1.0;
                vi = self.c;
                ui += self.d;
            }
            v[idx] = vi;
            u[idx] = ui;
        }
        Ok(spikes)
    }
}

impl Module for IzhikevichNeuron {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

// ============================================================================
// 4. Event-Driven BitPacked1 Spike Linear (`BitPackedSpikeLinear`)
// ============================================================================

/// Event-driven linear layer that compresses presynaptic binary spikes to 1-bit `BitPacked1`
/// (32x HBM savings) and executes add-only skip-zero `bitpacked_spike_matmul`.
pub struct BitPackedSpikeLinear {
    pub in_features: usize,
    pub out_features: usize,
    /// Weight stored as `[in_features, out_features]` for cache-contiguous row accumulation on active spikes.
    pub weight: DenseTensor,
    pub bias: Option<DenseTensor>,
}

impl BitPackedSpikeLinear {
    pub fn new(
        ctx: &ComputeContext,
        in_features: usize,
        out_features: usize,
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let std = (1.0 / (in_features as f32)).sqrt();
        let w_data: Vec<f32> = (0..in_features * out_features)
            .map(|_| rng.next_normal(std))
            .collect();
        let weight = DenseTensor::from_f32_slice(
            ctx,
            &[in_features as i64, out_features as i64],
            &w_data,
        )?;
        let bias = if with_bias {
            Some(DenseTensor::zeros_f32(ctx, &[out_features as i64])?)
        } else {
            None
        };
        Ok(Self {
            in_features,
            out_features,
            weight,
            bias,
        })
    }

    /// Forward pass returning `(output [M, out_features], active_spike_count, spike_density)`.
    pub fn forward_events(
        &self,
        ctx: &ComputeContext,
        spikes: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, usize, f32)> {
        let r = spikes.rank();
        let d = spikes.dims();
        if r != 2 || d[1] != self.in_features {
            return Err(ComputeError::InvalidArgument(
                "BitPackedSpikeLinear: expected 2D spikes [M, in_features]",
            ));
        }
        let m = d[0];
        let sh = spikes.to_vec::<f32>(ctx)?;
        let packed = pack_spikes_bitpacked1(&sh, m, self.in_features)?;
        let (mut y, active) =
            bitpacked_spike_matmul(ctx, &packed, m, self.in_features, &self.weight)?;
        if let Some(ref b) = self.bias {
            let mut yh = y.to_vec::<f32>(ctx)?;
            let bh = b.to_vec::<f32>(ctx)?;
            for row in 0..m {
                for j in 0..self.out_features {
                    yh[row * self.out_features + j] += bh[j];
                }
            }
            y = DenseTensor::from_f32_slice(
                ctx,
                &[m as i64, self.out_features as i64],
                &yh,
            )?;
        }
        let density = (active as f32) / ((m * self.in_features).max(1) as f32);
        Ok((y, active, density))
    }
}

impl Module for BitPackedSpikeLinear {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = vec![&self.weight];
        if let Some(ref b) = self.bias {
            p.push(b);
        }
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = vec![&mut self.weight];
        if let Some(ref mut b) = self.bias {
            p.push(b);
        }
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = vec![(join_param_path(prefix, "weight"), &self.weight)];
        if let Some(ref b) = self.bias {
            p.push((join_param_path(prefix, "bias"), b));
        }
        p
    }
}

// ============================================================================
// 5. Online 3-Factor e-prop Layer (`EpropLinear`) & Pair-Based STDP (`StdpSynapse`)
// ============================================================================

/// Biologically plausible e-prop spiking linear layer (Bellec et al. 2020):
/// maintains local presynaptic & eligibility traces and updates weights online using only
/// instantaneous broadcast learning signals (`O(1)` memory in sequence length, zero BPTT).
pub struct EpropLinear {
    pub in_features: usize,
    pub out_features: usize,
    /// Weight `[in_features, out_features]`.
    pub weight: Vec<f32>,
    pub beta_mem: f32,
    pub decay_elig: f32,
    pub threshold: f32,
    pub surrogate: SurrogateGradKind,
    pub surrogate_alpha: f32,
    pub v_mem: Vec<f32>,
    pub e_pre: Vec<f32>,
    pub elig: Vec<f32>,
    pub dw_accum: Vec<f32>,
}

impl EpropLinear {
    pub fn new(
        in_features: usize,
        out_features: usize,
        beta_mem: f32,
        threshold: f32,
        rng: &mut SplitMix64,
    ) -> Self {
        let std = (1.0 / (in_features as f32)).sqrt();
        let weight: Vec<f32> = (0..in_features * out_features)
            .map(|_| rng.next_normal(std))
            .collect();
        Self {
            in_features,
            out_features,
            weight,
            beta_mem,
            decay_elig: beta_mem,
            threshold,
            surrogate: SurrogateGradKind::Triangular,
            surrogate_alpha: 0.5,
            v_mem: vec![0.0; out_features],
            e_pre: vec![0.0; in_features],
            elig: vec![0.0; in_features * out_features],
            dw_accum: vec![0.0; in_features * out_features],
        }
    }

    pub fn reset_state(&mut self) {
        self.v_mem.fill(0.0);
        self.e_pre.fill(0.0);
        self.elig.fill(0.0);
        self.dw_accum.fill(0.0);
    }

    /// Runs one online timestep: computes spikes + pseudo-derivatives and updates eligibility
    /// traces with broadcast `learning_signal` (`dL / ds_post`).
    pub fn step_and_accumulate(
        &mut self,
        x_pre: &[f32],
        learning_signal: Option<&[f32]>,
    ) -> ComputeResult<Vec<f32>> {
        if x_pre.len() != self.in_features {
            return Err(ComputeError::InvalidArgument("EpropLinear: x_pre length mismatch"));
        }
        let mut spikes = vec![0.0f32; self.out_features];
        let mut pseudo = vec![0.0f32; self.out_features];

        for j in 0..self.out_features {
            let mut cur = 0.0f32;
            for i in 0..self.in_features {
                if x_pre[i] != 0.0 {
                    cur += x_pre[i] * self.weight[i * self.out_features + j];
                }
            }
            let vp = self.beta_mem * self.v_mem[j] + cur;
            let s = if vp >= self.threshold { 1.0 } else { 0.0 };
            self.v_mem[j] = vp - s * self.threshold;
            spikes[j] = s;
            pseudo[j] = self.surrogate.derivative(vp - self.threshold, self.surrogate_alpha);
        }

        let zeros;
        let ls = match learning_signal {
            Some(sig) => sig,
            None => {
                zeros = vec![0.0f32; self.out_features];
                &zeros
            }
        };
        eligibility_trace_update(
            &mut self.e_pre,
            &mut self.elig,
            &mut self.dw_accum,
            x_pre,
            &pseudo,
            ls,
            self.beta_mem,
            self.decay_elig,
        )?;
        Ok(spikes)
    }

    /// Applies accumulated e-prop gradient `w -= lr * dw_accum` and zeroes the accumulator.
    pub fn apply_online_update(&mut self, lr: f32) {
        for (w, g) in self.weight.iter_mut().zip(self.dw_accum.iter_mut()) {
            *w -= lr * *g;
            *g = 0.0;
        }
    }
}

/// Pair-based Spike-Timing-Dependent Plasticity (`STDP`) synapse array.
/// Pre-before-post spikes trigger LTP (`+a_plus * x_pre`); post-before-pre triggers LTD (`-a_minus * x_post`).
pub struct StdpSynapse {
    pub in_features: usize,
    pub out_features: usize,
    pub weight: Vec<f32>,
    pub trace_pre: Vec<f32>,
    pub trace_post: Vec<f32>,
    pub decay_pre: f32,
    pub decay_post: f32,
    pub a_plus: f32,
    pub a_minus: f32,
    pub w_min: f32,
    pub w_max: f32,
}

impl StdpSynapse {
    pub fn new(
        in_features: usize,
        out_features: usize,
        init_weight: f32,
        decay_pre: f32,
        decay_post: f32,
        a_plus: f32,
        a_minus: f32,
    ) -> Self {
        Self {
            in_features,
            out_features,
            weight: vec![init_weight; in_features * out_features],
            trace_pre: vec![0.0; in_features],
            trace_post: vec![0.0; out_features],
            decay_pre,
            decay_post,
            a_plus,
            a_minus,
            w_min: 0.0,
            w_max: 2.0,
        }
    }

    pub fn update(&mut self, s_pre: &[f32], s_post: &[f32]) -> ComputeResult<()> {
        if s_pre.len() != self.in_features || s_post.len() != self.out_features {
            return Err(ComputeError::InvalidArgument("StdpSynapse::update: length mismatch"));
        }
        for i in 0..self.in_features {
            self.trace_pre[i] = self.decay_pre * self.trace_pre[i] + s_pre[i];
        }
        for j in 0..self.out_features {
            self.trace_post[j] = self.decay_post * self.trace_post[j] + s_post[j];
        }
        for i in 0..self.in_features {
            let pre_s = s_pre[i] > 0.5;
            let pre_t = self.trace_pre[i];
            let row = i * self.out_features;
            for j in 0..self.out_features {
                let mut dw = 0.0f32;
                if s_post[j] > 0.5 {
                    dw += self.a_plus * pre_t; // LTP: pre before post
                }
                if pre_s {
                    dw -= self.a_minus * self.trace_post[j]; // LTD: post before pre
                }
                if dw != 0.0 {
                    self.weight[row + j] = (self.weight[row + j] + dw).clamp(self.w_min, self.w_max);
                }
            }
        }
        Ok(())
    }
}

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

// ============================================================================
// 8. Adaptive Exponential LIF (`AelifNeuron` / AdEx + `AelifSpikingBlock`)
// ============================================================================

/// Adaptive Exponential Leaky Integrate-and-Fire neuron (AdEx / AELIF, Brette & Gerstner 2005)
/// backed by L1 `aelif_step` (CUDA + CPU) and analytical 2D coupled `(V, w)` surrogate backward.
pub struct AelifNeuron {
    pub num_neurons: usize,
    pub params: AelifParams,
    pub surrogate: SurrogateGradKind,
    pub surrogate_alpha: f32,
    /// Optional learnable per-neuron current gain scaling `I_eff = I * gain`.
    pub input_gain: DenseTensor,
}

impl AelifNeuron {
    pub fn new(
        ctx: &ComputeContext,
        num_neurons: usize,
        params: AelifParams,
        surrogate: SurrogateGradKind,
        surrogate_alpha: f32,
    ) -> ComputeResult<Self> {
        let input_gain =
            DenseTensor::from_f32_slice(ctx, &[num_neurons as i64], &vec![1.0f32; num_neurons])?;
        Ok(Self {
            num_neurons,
            params,
            surrogate,
            surrogate_alpha,
            input_gain,
        })
    }

    pub fn adapting(ctx: &ComputeContext, num_neurons: usize) -> ComputeResult<Self> {
        Self::new(ctx, num_neurons, AelifParams::adapting(), SurrogateGradKind::Atan, 2.0)
    }

    pub fn bursting(ctx: &ComputeContext, num_neurons: usize) -> ComputeResult<Self> {
        Self::new(ctx, num_neurons, AelifParams::bursting(), SurrogateGradKind::FastSigmoid, 4.0)
    }

    pub fn tonic(ctx: &ComputeContext, num_neurons: usize) -> ComputeResult<Self> {
        Self::new(ctx, num_neurons, AelifParams::tonic(), SurrogateGradKind::SuperSpike, 4.0)
    }

    pub fn step(
        &self,
        ctx: &ComputeContext,
        current: &DenseTensor,
        v_prev: &DenseTensor,
        w_prev: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
        aelif_step(ctx, current, v_prev, w_prev, self.params)
    }

    /// Runs a full temporal unroll over `inputs` (`T` steps of `[B, N]`).
    /// Returns `(spikes, v_final, w_final, v_prev_hist, v_pre_hist)`.
    pub fn forward_sequence(
        &self,
        ctx: &ComputeContext,
        inputs: &[DenseTensor],
    ) -> ComputeResult<(
        Vec<DenseTensor>,
        DenseTensor,
        DenseTensor,
        Vec<DenseTensor>,
        Vec<DenseTensor>,
    )> {
        if inputs.is_empty() {
            return Err(ComputeError::InvalidArgument("AelifNeuron::forward_sequence: empty inputs"));
        }
        let r = inputs[0].rank();
        let i64_d: Vec<i64> = inputs[0].dims()[..r].iter().map(|&v| v as i64).collect();
        let mut v = DenseTensor::from_f32_slice(
            ctx,
            &i64_d,
            &vec![self.params.e_leak; inputs[0].numel()],
        )?;
        let mut w = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut spikes = Vec::with_capacity(inputs.len());
        let mut v_prevs = Vec::with_capacity(inputs.len());
        let mut v_pres = Vec::with_capacity(inputs.len());

        for x in inputs {
            let (s, vn, wn, vp) = self.step(ctx, x, &v, &w)?;
            v_prevs.push(v);
            v_pres.push(vp);
            spikes.push(s);
            v = vn;
            w = wn;
        }
        Ok((spikes, v, w, v_prevs, v_pres))
    }

    /// Coupled 2D `(V, w)` BPTT backward across `T` steps; returns `d_inputs`.
    pub fn backward_sequence(
        &self,
        ctx: &ComputeContext,
        d_spikes: &[DenseTensor],
        v_prevs: &[DenseTensor],
        v_pres: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let t_len = d_spikes.len();
        if t_len == 0 || v_prevs.len() != t_len || v_pres.len() != t_len {
            return Err(ComputeError::InvalidArgument("AelifNeuron::backward_sequence: length mismatch"));
        }
        let r = d_spikes[0].rank();
        let i64_d: Vec<i64> = d_spikes[0].dims()[..r].iter().map(|&v| v as i64).collect();
        let mut dv_next = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut dw_next = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut d_inputs = Vec::with_capacity(t_len);

        for t in (0..t_len).rev() {
            let (dx, dv_prev, dw_prev) = aelif_step_bwd(
                ctx,
                &d_spikes[t],
                &dv_next,
                &dw_next,
                &v_prevs[t],
                &v_pres[t],
                self.params,
                self.surrogate,
                self.surrogate_alpha,
            )?;
            d_inputs.push(dx);
            dv_next = dv_prev;
            dw_next = dw_prev;
        }
        d_inputs.reverse();
        Ok(d_inputs)
    }
}

impl Module for AelifNeuron {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.input_gain]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.input_gain]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![(join_param_path(prefix, "input_gain"), &self.input_gain)]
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
